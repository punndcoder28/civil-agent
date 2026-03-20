"""Semantic retrieval cache for the general knowledge base.

Caches (query_embedding → retrieved documents) pairs in SQLite so repeated
or semantically similar queries skip the ChromaDB round-trip entirely.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from civil_agent import config

_DB_PATH = config.STATE_DIR / "retrieval_cache.db"


class GeneralKBCache:
    """
    SQLite-backed semantic cache for general KB retrieval results.

    Lookup uses cosine similarity between the incoming query embedding and all
    previously cached query embeddings.  If the best match exceeds
    `similarity_threshold`, the cached document list is returned without
    hitting ChromaDB.
    """

    def __init__(
        self,
        db_path: Path = _DB_PATH,
        similarity_threshold: float = config.WEB_CACHE_SIMILARITY_THRESHOLD,
    ) -> None:
        self.db_path = Path(db_path)
        self.threshold = similarity_threshold
        self._init_db()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS retrieval_cache (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text    TEXT    NOT NULL,
                    query_emb     BLOB    NOT NULL,
                    results_json  TEXT    NOT NULL,
                    created_at    REAL    NOT NULL
                )
            """)
            conn.commit()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denom) if denom > 1e-10 else 0.0

    @staticmethod
    def _emb_to_bytes(embedding: list[float]) -> bytes:
        return np.array(embedding, dtype=np.float32).tobytes()

    @staticmethod
    def _bytes_to_emb(data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.float32)

    @staticmethod
    def _docs_to_json(docs: list[Document]) -> str:
        return json.dumps([
            {"page_content": d.page_content, "metadata": d.metadata}
            for d in docs
        ])

    @staticmethod
    def _json_to_docs(raw: str) -> list[Document]:
        return [
            Document(page_content=r["page_content"], metadata=r["metadata"])
            for r in json.loads(raw)
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, query_embedding: list[float]) -> list[Document] | None:
        """
        Return cached documents if a similar query exists, else None.

        Scans all cached embeddings and returns the result set whose query
        embedding has the highest cosine similarity to `query_embedding`,
        provided it exceeds `self.threshold`.
        """
        q_vec = np.array(query_embedding, dtype=np.float32)

        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT query_emb, results_json FROM retrieval_cache"
            ).fetchall()

        if not rows:
            return None

        best_sim = -1.0
        best_results: str | None = None

        for emb_bytes, results_json in rows:
            cached_vec = self._bytes_to_emb(emb_bytes)
            sim = self._cosine(q_vec, cached_vec)
            if sim > best_sim:
                best_sim = sim
                best_results = results_json

        if best_sim >= self.threshold and best_results is not None:
            return self._json_to_docs(best_results)

        return None

    def set(
        self,
        query_text: str,
        query_embedding: list[float],
        docs: list[Document],
    ) -> None:
        """Store retrieval results for a query embedding."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """INSERT INTO retrieval_cache
                       (query_text, query_emb, results_json, created_at)
                   VALUES (?, ?, ?, ?)""",
                (
                    query_text,
                    self._emb_to_bytes(query_embedding),
                    self._docs_to_json(docs),
                    time.time(),
                ),
            )
            conn.commit()

    def clear(self) -> None:
        """Wipe all cached entries (useful after re-ingesting general docs)."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM retrieval_cache")
            conn.commit()

    def size(self) -> int:
        """Number of cached query→result pairs."""
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM retrieval_cache"
            ).fetchone()[0]
