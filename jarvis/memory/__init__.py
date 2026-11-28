"""File context and model-scoped SQLite vector memory."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import sqlite_vec


class MemoryStore:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.db_path = data_dir / "memory.db"
        self.projects_dir = data_dir / "projects"
        self.notes_dir = data_dir / "notes"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS embedding_indexes (name TEXT PRIMARY KEY, dimensions INTEGER)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS conversation_log ("
                "id INTEGER PRIMARY KEY, summary TEXT, project_tags TEXT, raw_turns TEXT, timestamp TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS projects (filename TEXT PRIMARY KEY, last_updated TEXT)"
            )

    def live_context(self) -> str:
        path = self.data_dir / "live_context.md"
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def update_live_context(self, content: str) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "live_context.md").write_text(content, encoding="utf-8")

    def project_names(self) -> list[str]:
        return sorted(p.stem for p in self.projects_dir.glob("*.md") if p.is_file())

    def project_file(self, name: str) -> str | None:
        path = self._project_path(name)
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def update_project_file(self, name: str, content: str) -> None:
        path = self._project_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO projects VALUES (?, ?)",
                (path.name, datetime.now().isoformat()),
            )

    def _project_path(self, name: str) -> Path:
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError("Project name must be a filename stem")
        return self.projects_dir / f"{name}.md"

    @staticmethod
    def _table(kind: str, index: str) -> str:
        return f"{kind}_{hashlib.sha256(index.encode()).hexdigest()}"

    @staticmethod
    def _exists(conn: sqlite3.Connection, table: str) -> bool:
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            is not None
        )

    def _index_table(
        self,
        conn: sqlite3.Connection,
        kind: str,
        index: str,
        dimensions: int,
        *,
        create: bool,
    ) -> str | None:
        if index == "legacy":
            row = conn.execute("SELECT sql FROM sqlite_master WHERE name = ?", (kind,)).fetchone()
            match = re.search(r"embedding\s+float\[(\d+)\]", row[0], re.I) if row else None
            if row is None and not create:
                return None
            if match is None:
                raise ValueError(
                    "Legacy vector tables are missing. Clear embeddings.index to create a new index."
                )
            stored = int(match[1])
            table = kind
        else:
            row = conn.execute(
                "SELECT dimensions FROM embedding_indexes WHERE name = ?",
                (index,),
            ).fetchone()
            stored = row[0] if row is not None else dimensions
            table = self._table(kind, index)
        if dimensions != stored:
            raise ValueError(
                f"Embedding index expects {stored} dimensions, received {dimensions}. "
                "Select the original model or configure a new embeddings.index."
            )
        if index != "legacy" and create:
            conn.execute(
                "INSERT OR IGNORE INTO embedding_indexes VALUES (?, ?)", (index, dimensions)
            )
            columns = (
                "summary TEXT, project_tags TEXT, raw_turns TEXT, timestamp TEXT"
                if kind == "sessions"
                else "content TEXT, source TEXT, chunk_index INTEGER, timestamp TEXT"
            )
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} "
                f"USING vec0(id INTEGER PRIMARY KEY, embedding FLOAT[{dimensions}], {columns})"
            )
            return table
        return table if self._exists(conn, table) else None

    @staticmethod
    def _vector(vector: list[float]) -> bytes:
        if not vector or any(not math.isfinite(v) for v in vector):
            raise ValueError("The embedding provider returned an empty or non-finite vector")
        return sqlite_vec.serialize_float32(vector)

    def save_session(
        self,
        summary: str,
        tags: list[str],
        turns: list[dict[str, str]],
        indexed_vector: tuple[str, list[float]] | None = None,
    ) -> None:
        values = (summary, json.dumps(tags), json.dumps(turns), datetime.now().isoformat())
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if indexed_vector is None:
                conn.execute(
                    "INSERT INTO conversation_log(summary, project_tags, raw_turns, timestamp) "
                    "VALUES (?, ?, ?, ?)",
                    values,
                )
            else:
                index, vector = indexed_vector
                table = self._index_table(conn, "sessions", index, len(vector), create=True)
                conn.execute(
                    f"INSERT INTO {table}(summary, project_tags, raw_turns, timestamp, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (*values, self._vector(vector)),
                )

    def replace_document(
        self, source: str, index: str, chunks: list[str], vectors: list[list[float]]
    ) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(vectors) or any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError("Provider returned an inconsistent batch of embeddings")
        timestamp = datetime.now().isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            table = self._index_table(conn, "corpus", index, len(vectors[0]), create=True)
            conn.execute(f"DELETE FROM {table} WHERE source = ?", (source,))
            conn.executemany(
                f"INSERT INTO {table}(content, embedding, source, chunk_index, timestamp) VALUES (?, ?, ?, ?, ?)",
                (
                    (chunk, self._vector(vector), source, number, timestamp)
                    for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
                ),
            )
        return len(chunks)

    def search(
        self, kind: str, index: str, vector: list[float], limit: int
    ) -> list[dict[str, Any]]:
        if kind not in {"sessions", "corpus"}:
            raise ValueError(f"Unknown memory collection: {kind}")
        if limit <= 0:
            return []
        with self._connect() as conn:
            table = self._index_table(conn, kind, index, len(vector), create=False)
            if table is None:
                return []
            columns = (
                "id, summary, project_tags, timestamp"
                if kind == "sessions"
                else "id, content, source, chunk_index"
            )
            rows = conn.execute(
                f"SELECT {columns}, distance FROM {table} WHERE embedding MATCH ? AND k = ? ORDER BY distance",
                (self._vector(vector), limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def _tables(self, conn: sqlite3.Connection, kind: str) -> Iterator[str]:
        if self._exists(conn, kind):
            yield kind
        for (index,) in conn.execute("SELECT name FROM embedding_indexes").fetchall():
            table = self._table(kind, index)
            if self._exists(conn, table):
                yield table

    def has_vectors(self) -> bool:
        with self._connect() as conn:
            return any(
                conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() is not None
                for kind in ("sessions", "corpus")
                for table in self._tables(conn, kind)
            )

    def counts(self) -> tuple[int, int, int]:
        with self._connect() as conn:
            sessions = conn.execute("SELECT count(*) FROM conversation_log").fetchone()[0]
            sessions += sum(
                conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in self._tables(conn, "sessions")
            )
            chunks = sum(
                conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in self._tables(conn, "corpus")
            )
        return sessions, chunks, len(self.project_names())

    def corpus_sources(self) -> list[tuple[str, int, str]]:
        totals: dict[str, int] = defaultdict(int)
        first_seen: dict[str, str] = {}
        with self._connect() as conn:
            for table in self._tables(conn, "corpus"):
                for source, count, timestamp in conn.execute(
                    f"SELECT source, count(*), min(timestamp) FROM {table} GROUP BY source"
                ):
                    totals[source] += count
                    first_seen[source] = min(first_seen.get(source, timestamp), timestamp)
        return [
            (source, totals[source], timestamp)
            for source, timestamp in sorted(
                first_seen.items(), key=lambda row: row[1], reverse=True
            )
        ]

    def forget_document(self, source: str) -> int:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return sum(
                conn.execute(f"DELETE FROM {table} WHERE source = ?", (source,)).rowcount
                for table in self._tables(conn, "corpus")
            )

    def saved_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Recent sessions across indexes, including older and unembedded records."""
        with self._connect() as conn:
            tables = ["conversation_log", *self._tables(conn, "sessions")]
            rows = []
            for table in tables:
                rows.extend(
                    conn.execute(
                        f"SELECT summary, raw_turns, timestamp FROM {table} ORDER BY timestamp DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                )
        return sorted((dict(row) for row in rows), key=lambda row: row["timestamp"], reverse=True)[
            :limit
        ]
