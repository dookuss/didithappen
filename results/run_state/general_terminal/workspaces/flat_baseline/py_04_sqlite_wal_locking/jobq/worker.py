"""Job enqueue and worker claim logic."""

from __future__ import annotations
import time
from pathlib import Path
from jobq.db import get_connection


def enqueue_jobs(db_path: Path, payloads: list[str]) -> None:
    conn = get_connection(db_path)
    try:
        conn.executemany("INSERT INTO jobs(payload, status) VALUES (?, 'pending')", [(p,) for p in payloads])
        conn.commit()
    finally:
        conn.close()


def claim_next_job(db_path: Path, worker_id: str) -> int | None:
    """Atomically claim one pending job and return its job id, or None."""
    conn = get_connection(db_path)
    try:
        # BUG: non-atomic SELECT then sleep then UPDATE allows duplicate claims across workers
        row = conn.execute(
            "SELECT id FROM jobs WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        time.sleep(0.002)
        conn.execute(
            "UPDATE jobs SET status = 'claimed', worker_id = ? WHERE id = ?",
            (worker_id, row["id"]),
        )
        conn.commit()
        return int(row["id"])
    finally:
        conn.close()
