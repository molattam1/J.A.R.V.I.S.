"""
Memory system — 4 layers.
Layer 1: live_context.md (file, always loaded)
Layer 2: sessions (sqlite-vec, vector search)
Layer 3: corpus (sqlite-vec, vector search)
Layer 4: projects/*.md (files, loaded whole on keyword match)
"""

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import sqlite_vec

DATA_DIR       = Path(__file__).parent.parent.parent / "data"
MEMORY_DB_PATH = DATA_DIR / "memory.db"
PROJECTS_DIR   = DATA_DIR / "projects"
NOTES_DIR      = DATA_DIR / "notes"


# ---------------------------------------------------------------------------
# DB lifecycle — called explicitly from transport, never on import
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create DB, tables, and required data directories. Call once at startup."""
    os.makedirs(MEMORY_DB_PATH.parent, exist_ok=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    NOTES_DIR.mkdir(parents=True, exist_ok=True)

    conn = _connect()
    cur = conn.cursor()

    cur.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS sessions USING vec0("
        "  id INTEGER PRIMARY KEY,"
        "  summary TEXT,"
        "  embedding FLOAT[384],"
        "  project_tags TEXT,"
        "  raw_turns TEXT,"
        "  timestamp TEXT"
        ")"
    )

    cur.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS corpus USING vec0("
        "  id INTEGER PRIMARY KEY,"
        "  content TEXT,"
        "  embedding FLOAT[384],"
        "  source TEXT,"
        "  chunk_index INTEGER,"
        "  timestamp TEXT"
        ")"
    )

    cur.execute(
        "CREATE TABLE IF NOT EXISTS projects ("
        "  filename TEXT PRIMARY KEY,"
        "  last_updated TEXT"
        ")"
    )

    conn.commit()
    conn.close()


def _connect() -> sqlite3.Connection:
    """Open a fresh connection with sqlite-vec loaded."""
    conn = sqlite3.connect(MEMORY_DB_PATH)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Layer 1 — Live Context
# ---------------------------------------------------------------------------

def get_live_context() -> str:
    live_path = DATA_DIR / "live_context.md"
    if live_path.exists():
        return live_path.read_text()
    return ""


def update_live_context(new_content: str) -> None:
    live_path = DATA_DIR / "live_context.md"
    live_path.parent.mkdir(exist_ok=True)
    live_path.write_text(new_content)


# ---------------------------------------------------------------------------
# Layer 2 — Session memory
# ---------------------------------------------------------------------------

def save_session(
    summary: str,
    embedding: list[float],
    project_tags: list[str],
    turns: list[dict],
) -> int:
    """Persist a completed session. Returns new rowid."""
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO sessions(summary, embedding, project_tags, raw_turns, timestamp)"
        " VALUES (?, ?, ?, ?, ?)",
        (
            summary,
            json.dumps(embedding),
            json.dumps(project_tags),
            json.dumps(turns),
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid  # type: ignore[return-value]


def search_sessions(
    query_vec: list[float],
    k: int = 3,
    project_tag: Optional[str] = None,
) -> list[dict]:
    """
    KNN search over session embeddings.
    project_tag filter is applied post-hoc — vec0 0.1.x does not support
    combining MATCH with metadata WHERE in the same query.
    """
    conn = _connect()
    rows = conn.execute(
        "SELECT id, summary, project_tags, timestamp, distance"
        " FROM sessions WHERE embedding MATCH ? AND k=?",
        (json.dumps(query_vec), k * 3),  # over-fetch for post-filter
    ).fetchall()
    conn.close()

    results = [dict(r) for r in rows]
    if project_tag:
        results = [
            r for r in results if project_tag in json.loads(r["project_tags"])
        ]
    return results[:k]


# ---------------------------------------------------------------------------
# Layer 3 — Knowledge corpus
# ---------------------------------------------------------------------------

def save_corpus_chunk(
    content: str,
    embedding: list[float],
    source: str,
    chunk_index: int,
) -> int:
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO corpus(content, embedding, source, chunk_index, timestamp)"
        " VALUES (?, ?, ?, ?, ?)",
        (content, json.dumps(embedding), source, chunk_index, datetime.now().isoformat()),
    )
    conn.commit()
    rowid = cur.lastrowid
    conn.close()
    return rowid  # type: ignore[return-value]


def search_corpus(query_vec: list[float], k: int = 5) -> list[dict]:
    conn = _connect()
    rows = conn.execute(
        "SELECT id, content, source, chunk_index, distance"
        " FROM corpus WHERE embedding MATCH ? AND k=?",
        (json.dumps(query_vec), k),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Layer 4 — Project files
# ---------------------------------------------------------------------------

def scan_projects() -> list[str]:
    """Return stems of all .md files in data/projects/ (excludes .gitkeep)."""
    if not PROJECTS_DIR.exists():
        return []
    return [p.stem for p in PROJECTS_DIR.glob("*.md") if p.stem != ".gitkeep"]


def load_project_file(project_name: str) -> Optional[str]:
    project_path = PROJECTS_DIR / f"{project_name}.md"
    if project_path.exists():
        return project_path.read_text()
    return None


def update_project_file(project_name: str, content: str) -> None:
    project_path = PROJECTS_DIR / f"{project_name}.md"
    project_path.parent.mkdir(exist_ok=True)
    project_path.write_text(content)

    conn = _connect()
    conn.execute(
        "INSERT OR REPLACE INTO projects (filename, last_updated) VALUES (?, ?)",
        (f"{project_name}.md", datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()
