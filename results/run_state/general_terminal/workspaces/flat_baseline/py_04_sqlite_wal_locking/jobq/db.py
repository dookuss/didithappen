"""SQLite connection setup for concurrent job queue."""

from __future__ import annotations
import sqlite3
from pathlib import Path


def get_connection(db_path: Path) -> sqlite3.Connection:
    # BUG: timeout=0.0, no WAL mode, no busy_timeout -> concurrent writers fail
    conn = sqlite3.connect(str(db_path), timeout=0.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                payload TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                worker_id TEXT
            )
            """
        )
        conn.commit()
    finally:
        conn.close()
