"""SQLite database layer with strictly parameterized queries."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from src.config import config


@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Provide a transactional database connection context."""
    path = db_path or config.db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


class Database:
    """Encapsulates all database operations using parameterized queries."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or config.db_path
        self.init_db()

    def init_db(self) -> None:
        """Create database tables and indices if they do not exist."""
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    faiss_id INTEGER NOT NULL,
                    FOREIGN KEY(doc_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_faiss_id ON chunks(faiss_id);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);"
            )

    def insert_document(self, title: str, source: str) -> int:
        """Insert a new document or return existing document id by source."""
        now = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM documents WHERE source = ?;",
                (source,),
            )
            row = cursor.fetchone()
            if row:
                return int(row["id"])

            cursor.execute(
                """
                INSERT INTO documents (title, source, created_at)
                VALUES (?, ?, ?);
                """,
                (title, source, now),
            )
            return int(cursor.lastrowid)

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """Retrieve document metadata by document ID."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, title, source, created_at FROM documents WHERE id = ?;",
                (doc_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_document_by_source(self, source: str) -> Optional[Dict[str, Any]]:
        """Retrieve document metadata by source string."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, title, source, created_at FROM documents WHERE source = ?;",
                (source,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Return all documents ordered by ID."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, title, source, created_at FROM documents ORDER BY id ASC;"
            )
            return [dict(row) for row in cursor.fetchall()]

    def insert_chunks(self, chunks: List[Dict[str, Any]]) -> List[int]:
        """Batch insert chunks with parameterized query.

        Expected chunk dict keys: doc_id, text, position, faiss_id.
        """
        if not chunks:
            return []

        inserted_ids: List[int] = []
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            for chunk in chunks:
                cursor.execute(
                    """
                    INSERT INTO chunks (doc_id, text, position, faiss_id)
                    VALUES (?, ?, ?, ?);
                    """,
                    (
                        int(chunk["doc_id"]),
                        str(chunk["text"]),
                        int(chunk["position"]),
                        int(chunk["faiss_id"]),
                    ),
                )
                inserted_ids.append(int(cursor.lastrowid))
        return inserted_ids

    def get_chunk_by_faiss_id(self, faiss_id: int) -> Optional[Dict[str, Any]]:
        """Hydrate chunk with document metadata by faiss_id."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT c.id, c.doc_id, c.text, c.position, c.faiss_id,
                       d.title AS doc_title, d.source AS doc_source
                FROM chunks c
                JOIN documents d ON c.doc_id = d.id
                WHERE c.faiss_id = ?;
                """,
                (faiss_id,),
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def get_chunks_by_faiss_ids(self, faiss_ids: List[int]) -> List[Dict[str, Any]]:
        """Hydrate multiple chunks preserving the input order of faiss_ids."""
        if not faiss_ids:
            return []

        placeholders = ",".join("?" for _ in faiss_ids)
        query = f"""
            SELECT c.id, c.doc_id, c.text, c.position, c.faiss_id,
                   d.title AS doc_title, d.source AS doc_source
            FROM chunks c
            JOIN documents d ON c.doc_id = d.id
            WHERE c.faiss_id IN ({placeholders});
        """
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(query, tuple(faiss_ids))
            rows = [dict(r) for r in cursor.fetchall()]

        # Map by faiss_id to preserve the caller's ranked order
        by_faiss = {r["faiss_id"]: r for r in rows}
        ordered = [by_faiss[fid] for fid in faiss_ids if fid in by_faiss]
        return ordered

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Return all chunks with document details."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT c.id, c.doc_id, c.text, c.position, c.faiss_id,
                       d.title AS doc_title, d.source AS doc_source
                FROM chunks c
                JOIN documents d ON c.doc_id = d.id
                ORDER BY c.id ASC;
                """
            )
            return [dict(row) for row in cursor.fetchall()]

    def log_query(self, query: str, answer: str, latency_ms: float) -> int:
        """Log a user query and its response latency."""
        now = datetime.now(timezone.utc).isoformat()
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO queries (query, answer, latency_ms, created_at)
                VALUES (?, ?, ?, ?);
                """,
                (query, answer, float(latency_ms), now),
            )
            return int(cursor.lastrowid)

    def get_query_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent query history."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, query, answer, latency_ms, created_at
                FROM queries
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_stats(self) -> Dict[str, Any]:
        """Compute summary statistics across documents, chunks, and queries."""
        with get_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS count FROM documents;")
            doc_count = cursor.fetchone()["count"]

            cursor.execute("SELECT COUNT(*) AS count FROM chunks;")
            chunk_count = cursor.fetchone()["count"]

            cursor.execute(
                """
                SELECT COUNT(*) AS count,
                       COALESCE(AVG(latency_ms), 0.0) AS avg_latency,
                       COALESCE(MAX(latency_ms), 0.0) AS max_latency
                FROM queries;
                """
            )
            q_row = cursor.fetchone()

            return {
                "document_count": doc_count,
                "chunk_count": chunk_count,
                "query_count": q_row["count"],
                "avg_latency_ms": round(float(q_row["avg_latency"]), 2),
                "max_latency_ms": round(float(q_row["max_latency"]), 2),
            }

    def reset_db(self) -> None:
        """Clear all records from database tables."""
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM queries;")
            conn.execute("DELETE FROM chunks;")
            conn.execute("DELETE FROM documents;")


db = Database()
