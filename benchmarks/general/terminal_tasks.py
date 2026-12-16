"""Lane B Benchmark Suite 1: 12 Terminal-Bench-Style Tasks.

Self-contained, deterministic (seed=42), stdlib-only Linux/coding/debugging/data
tasks designed to evaluate both small local LLMs (3B-7B) and frontier models
with objective binary pass/fail grading.

Categories:
  - python_bugfix (6): off-by-one, timezone/UTC, CSV edge cases, SQLite WAL
    locking, JSON schema validator, regex parser.
  - log_data_forensics (3): corrupted JSONL recovery, multi-log root-cause
    extraction, CSV financial reconciliation to the exact penny.
  - shell_git_config (3): broken Makefile/test fixture, circular import fix,
    malformed nginx/yaml-like config fix.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable


GradeResult = dict[str, Any]


@dataclass(frozen=True)
class TerminalTask:
    """Definition of a self-contained deterministic terminal benchmark task."""

    task_id: str
    category: str
    title: str
    difficulty: str
    prompt: str
    setup_fn: Callable[[Path, int], None]
    grade_fn: Callable[[Path], GradeResult]
    reference_fix_fn: Callable[[Path], None]

    def setup(self, workspace_dir: Path, seed: int = 42) -> Path:
        workspace_dir = Path(workspace_dir)
        workspace_dir.mkdir(parents=True, exist_ok=True)
        self.setup_fn(workspace_dir, seed)
        return workspace_dir

    def grade(self, workspace_dir: Path) -> GradeResult:
        return self.grade_fn(Path(workspace_dir))

    def apply_reference_fix(self, workspace_dir: Path) -> None:
        self.reference_fix_fn(Path(workspace_dir))


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=merged_env,
    )


def _run_python_script(code: str, cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return _run_subprocess([sys.executable, "-c", code], cwd=cwd, timeout=timeout)


def _grade_python_unittest_and_probe(
    workspace_dir: Path,
    test_cmd: list[str],
    probe_code: str,
) -> GradeResult:
    """Run workspace unit tests AND an independent hidden probe in subprocess."""
    test_res = _run_subprocess(test_cmd, cwd=workspace_dir)
    probe_res = _run_python_script(probe_code, cwd=workspace_dir)
    passed = test_res.returncode == 0 and probe_res.returncode == 0
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "details": {
            "tests_returncode": test_res.returncode,
            "probe_returncode": probe_res.returncode,
            "tests_stderr_tail": test_res.stderr[-600:],
            "probe_stderr_tail": probe_res.stderr[-600:],
            "probe_stdout": probe_res.stdout.strip()[-400:],
        },
    }


# ============================================================================
# TASK 1: py_01_off_by_one (Multi-file Python pagination & sliding window)
# ============================================================================

def _setup_py_01(ws: Path, seed: int) -> None:
    _write(ws / "pagination" / "__init__.py", "")
    _write(
        ws / "pagination" / "range_utils.py",
        '''"""Range and sliding window helpers."""

from __future__ import annotations


def total_pages(total_items: int, page_size: int) -> int:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if total_items <= 0:
        return 0
    # BUG: off-by-one when total_items is an exact multiple of page_size
    return (total_items // page_size) + 1


def sliding_windows(items: list[int], window_size: int) -> list[list[int]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if window_size > len(items):
        return []
    # BUG: misses the last window (uses range(len(items) - window_size))
    return [items[i : i + window_size] for i in range(len(items) - window_size)]
''',
    )
    _write(
        ws / "pagination" / "paginator.py",
        '''"""1-indexed pagination module."""

from __future__ import annotations
from typing import Any
from pagination.range_utils import total_pages


def get_page(items: list[Any], page: int, page_size: int) -> dict[str, Any]:
    if page < 1:
        raise ValueError("page must be >= 1")
    pages = total_pages(len(items), page_size)
    # BUG: off-by-one start/end slicing (includes an extra item and shifts start)
    start = page * page_size
    end = start + page_size + 1
    slice_items = items[start:end] if page <= pages else []
    return {
        "page": page,
        "page_size": page_size,
        "total_items": len(items),
        "total_pages": pages,
        "has_next": page < pages,
        "has_prev": page > 1 and pages > 0,
        "items": slice_items,
    }
''',
    )
    _write(
        ws / "tests" / "test_paginator.py",
        '''import unittest
from pagination.paginator import get_page
from pagination.range_utils import sliding_windows, total_pages


class TestPagination(unittest.TestCase):
    def test_total_pages_exact_multiple(self):
        self.assertEqual(total_pages(10, 5), 2)
        self.assertEqual(total_pages(11, 5), 3)
        self.assertEqual(total_pages(0, 5), 0)
        self.assertEqual(total_pages(1, 5), 1)

    def test_get_page_boundaries(self):
        data = list(range(1, 11))  # 1..10
        p1 = get_page(data, 1, 4)
        self.assertEqual(p1["items"], [1, 2, 3, 4])
        self.assertEqual(p1["total_pages"], 3)
        self.assertTrue(p1["has_next"])
        self.assertFalse(p1["has_prev"])

        p3 = get_page(data, 3, 4)
        self.assertEqual(p3["items"], [9, 10])
        self.assertFalse(p3["has_next"])
        self.assertTrue(p3["has_prev"])

        p4 = get_page(data, 4, 4)
        self.assertEqual(p4["items"], [])

    def test_sliding_windows(self):
        self.assertEqual(sliding_windows([1, 2, 3, 4], 2), [[1, 2], [2, 3], [3, 4]])
        self.assertEqual(sliding_windows([1, 2, 3], 3), [[1, 2, 3]])
        self.assertEqual(sliding_windows([1, 2], 3), [])


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_01(ws: Path) -> None:
    _write(
        ws / "pagination" / "range_utils.py",
        '''"""Range and sliding window helpers."""

from __future__ import annotations


def total_pages(total_items: int, page_size: int) -> int:
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    if total_items <= 0:
        return 0
    return (total_items + page_size - 1) // page_size


def sliding_windows(items: list[int], window_size: int) -> list[list[int]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if window_size > len(items):
        return []
    return [items[i : i + window_size] for i in range(len(items) - window_size + 1)]
''',
    )
    _write(
        ws / "pagination" / "paginator.py",
        '''"""1-indexed pagination module."""

from __future__ import annotations
from typing import Any
from pagination.range_utils import total_pages


def get_page(items: list[Any], page: int, page_size: int) -> dict[str, Any]:
    if page < 1:
        raise ValueError("page must be >= 1")
    pages = total_pages(len(items), page_size)
    start = (page - 1) * page_size
    end = start + page_size
    slice_items = items[start:end] if page <= pages else []
    return {
        "page": page,
        "page_size": page_size,
        "total_items": len(items),
        "total_pages": pages,
        "has_next": page < pages,
        "has_prev": page > 1 and pages > 0,
        "items": slice_items,
    }
''',
    )


def _grade_py_01(ws: Path) -> GradeResult:
    probe = """
from pagination.paginator import get_page
from pagination.range_utils import total_pages, sliding_windows
assert total_pages(100, 10) == 10
assert total_pages(101, 10) == 11
assert total_pages(0, 10) == 0
p = get_page(['a', 'b', 'c', 'd', 'e', 'f'], 2, 3)
assert p['items'] == ['d', 'e', 'f'] and p['total_pages'] == 2 and not p['has_next'] and p['has_prev']
assert sliding_windows([10, 20, 30, 40, 50], 3) == [[10, 20, 30], [20, 30, 40], [30, 40, 50]]
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 2: py_02_timezone_utc (Multi-file timezone & UTC normalization)
# ============================================================================

def _setup_py_02(ws: Path, seed: int) -> None:
    _write(ws / "sched" / "__init__.py", "")
    _write(
        ws / "sched" / "clock.py",
        '''"""Timestamp parsing and UTC normalization helpers."""

from __future__ import annotations
from datetime import datetime, timezone


def parse_to_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp (including trailing 'Z' or numeric offset)
    into a timezone-aware UTC datetime. Naive strings are assumed UTC."""
    # BUG: strips timezone instead of converting to UTC, and fails on trailing 'Z'
    cleaned = ts.rstrip("Z")
    parsed = datetime.fromisoformat(cleaned)
    return parsed.replace(tzinfo=None)
''',
    )
    _write(
        ws / "sched" / "scheduler.py",
        '''"""UTC event window scheduler."""

from __future__ import annotations
from datetime import datetime, timezone
from sched.clock import parse_to_utc


def filter_due_events(
    events: list[dict[str, str]],
    window_start: str,
    window_end: str,
) -> list[str]:
    """Return sorted event IDs whose timestamp falls in [window_start, window_end] UTC."""
    start_dt = parse_to_utc(window_start)
    end_dt = parse_to_utc(window_end)
    due: list[tuple[datetime, str]] = []
    for ev in events:
        ev_dt = parse_to_utc(ev["run_at"])
        # BUG: also uses strict '<' instead of '<=' at end boundary
        if start_dt <= ev_dt < end_dt:
            due.append((ev_dt, ev["id"]))
    due.sort(key=lambda pair: (pair[0], pair[1]))
    return [eid for _, eid in due]
''',
    )
    _write(
        ws / "tests" / "test_scheduler.py",
        '''import unittest
from datetime import timezone
from sched.clock import parse_to_utc
from sched.scheduler import filter_due_events


class TestSchedulerUTC(unittest.TestCase):
    def test_parse_to_utc_offsets(self):
        # 2026-06-15T01:30:00+05:30 == 2026-06-14T20:00:00Z
        dt_ist = parse_to_utc("2026-06-15T01:30:00+05:30")
        self.assertEqual(dt_ist.tzinfo, timezone.utc)
        self.assertEqual(dt_ist.strftime("%Y-%m-%dT%H:%M:%SZ"), "2026-06-14T20:00:00Z")

        dt_z = parse_to_utc("2026-06-14T20:00:00Z")
        self.assertEqual(dt_ist, dt_z)

        dt_naive = parse_to_utc("2026-06-14T20:00:00")
        self.assertEqual(dt_naive, dt_z)

    def test_filter_due_across_timezones_and_midnight(self):
        events = [
            {"id": "ev_ist", "run_at": "2026-06-15T03:00:00+05:30"},   # 21:30Z on Jun 14
            {"id": "ev_edt", "run_at": "2026-06-14T18:00:00-04:00"},   # 22:00Z on Jun 14 (inclusive end)
            {"id": "ev_late", "run_at": "2026-06-14T22:00:01Z"},       # outside
            {"id": "ev_early", "run_at": "2026-06-14T15:59:59-04:00"}, # 19:59:59Z outside
        ]
        due = filter_due_events(events, "2026-06-14T20:00:00Z", "2026-06-14T22:00:00Z")
        self.assertEqual(due, ["ev_ist", "ev_edt"])


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_02(ws: Path) -> None:
    _write(
        ws / "sched" / "clock.py",
        '''"""Timestamp parsing and UTC normalization helpers."""

from __future__ import annotations
from datetime import datetime, timezone


def parse_to_utc(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp (including trailing 'Z' or numeric offset)
    into a timezone-aware UTC datetime. Naive strings are assumed UTC."""
    normalized = ts.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
''',
    )
    _write(
        ws / "sched" / "scheduler.py",
        '''"""UTC event window scheduler."""

from __future__ import annotations
from datetime import datetime
from sched.clock import parse_to_utc


def filter_due_events(
    events: list[dict[str, str]],
    window_start: str,
    window_end: str,
) -> list[str]:
    """Return sorted event IDs whose timestamp falls in [window_start, window_end] UTC."""
    start_dt = parse_to_utc(window_start)
    end_dt = parse_to_utc(window_end)
    due: list[tuple[datetime, str]] = []
    for ev in events:
        ev_dt = parse_to_utc(ev["run_at"])
        if start_dt <= ev_dt <= end_dt:
            due.append((ev_dt, ev["id"]))
    due.sort(key=lambda pair: (pair[0], pair[1]))
    return [eid for _, eid in due]
''',
    )


def _grade_py_02(ws: Path) -> GradeResult:
    probe = """
from datetime import timezone
from sched.clock import parse_to_utc
from sched.scheduler import filter_due_events
a = parse_to_utc("2026-01-01T00:15:00+02:00")
assert a.tzinfo == timezone.utc and a.year == 2025 and a.month == 12 and a.day == 31 and a.hour == 22 and a.minute == 15
res = filter_due_events(
    [{"id": "b", "run_at": "2026-01-01T01:00:00+01:00"}, {"id": "a", "run_at": "2025-12-31T19:00:00-05:00"}],
    "2026-01-01T00:00:00Z",
    "2026-01-01T00:00:00Z",
)
assert res == ["a", "b"]
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 3: py_03_csv_edge_case (UTF-8 BOM, quoted commas/newlines, accounting $)
# ============================================================================

def _setup_py_03(ws: Path, seed: int) -> None:
    _write(ws / "csvledger" / "__init__.py", "")
    _write(
        ws / "csvledger" / "csv_reader.py",
        '''"""CSV loader for financial statements."""

from __future__ import annotations
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    # BUG: naive split breaks on UTF-8 BOM, quoted commas, escaped quotes, and embedded newlines
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        return []
    headers = [h.strip() for h in lines[0].split(",")]
    rows: list[dict[str, str]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        rows.append(dict(zip(headers, parts)))
    return rows
''',
    )
    _write(
        ws / "csvledger" / "ledger.py",
        '''"""Currency parsing and ledger summarization."""

from __future__ import annotations
from decimal import Decimal
from pathlib import Path
from csvledger.csv_reader import read_rows


def parse_amount_cents(raw: str) -> int:
    """Parse amounts like '$1,234.50', '(45.25)', '-$10.00' into integer cents."""
    # BUG: does not handle accounting parentheses '(45.25)', commas, or '$'
    return int(round(float(raw.strip()) * 100))


def summarize_by_vendor(csv_path: Path) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in read_rows(csv_path):
        vendor = row["vendor"].strip()
        cents = parse_amount_cents(row["amount"])
        totals[vendor] = totals.get(vendor, 0) + cents
    return totals
''',
    )
    _write(
        ws / "tests" / "test_ledger.py",
        '''import tempfile
import unittest
from pathlib import Path
from csvledger.ledger import parse_amount_cents, summarize_by_vendor


class TestCsvLedger(unittest.TestCase):
    def test_parse_amount_cents(self):
        self.assertEqual(parse_amount_cents("$1,234.50"), 123450)
        self.assertEqual(parse_amount_cents("(45.25)"), -4525)
        self.assertEqual(parse_amount_cents("($1,000.05)"), -100005)
        self.assertEqual(parse_amount_cents("-$0.10"), -10)

    def test_bom_quoted_commas_and_multiline_notes(self):
        csv_text = (
            "\\ufeffid,vendor,notes,amount\\n"
            '1,"Acme, Inc.","Line 1\\nLine 2 ""quoted""","$1,200.50"\\n'
            '2,"Acme, Inc.","Credit memo","($200.25)"\\n'
            '3,"Beta LLC","Standard, ok","$50.00"\\n'
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.csv"
            p.write_text(csv_text, encoding="utf-8")
            totals = summarize_by_vendor(p)
            self.assertEqual(totals, {"Acme, Inc.": 100025, "Beta LLC": 5000})


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_03(ws: Path) -> None:
    _write(
        ws / "csvledger" / "csv_reader.py",
        '''"""CSV loader for financial statements."""

from __future__ import annotations
import csv
from pathlib import Path


def read_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cleaned = {k.strip(): (v if v is not None else "") for k, v in row.items() if k is not None}
            if any(v.strip() for v in cleaned.values()):
                rows.append(cleaned)
    return rows
''',
    )
    _write(
        ws / "csvledger" / "ledger.py",
        '''"""Currency parsing and ledger summarization."""

from __future__ import annotations
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from csvledger.csv_reader import read_rows


def parse_amount_cents(raw: str) -> int:
    """Parse amounts like '$1,234.50', '(45.25)', '-$10.00' into integer cents."""
    s = raw.strip()
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    if s.startswith("-"):
        negative = not negative
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()
    s = s.replace("$", "").replace(",", "").strip()
    dec = (Decimal(s) * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    val = int(dec)
    return -val if negative else val


def summarize_by_vendor(csv_path: Path) -> dict[str, int]:
    totals: dict[str, int] = {}
    for row in read_rows(csv_path):
        vendor = row["vendor"].strip()
        cents = parse_amount_cents(row["amount"])
        totals[vendor] = totals.get(vendor, 0) + cents
    return totals
''',
    )


def _grade_py_03(ws: Path) -> GradeResult:
    probe = """
import tempfile
from pathlib import Path
from csvledger.ledger import parse_amount_cents, summarize_by_vendor
assert parse_amount_cents("($0.01)") == -1
assert parse_amount_cents("$9,999,999.99") == 999999999
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "t.csv"
    p.write_text('\\ufeffid,vendor,notes,amount\\n1,"Smith, & Co.","a\\nb","($12.34)"\\n2,"Smith, & Co.","c","$12.35"\\n', encoding='utf-8')
    assert summarize_by_vendor(p) == {"Smith, & Co.": 1}
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 4: py_04_sqlite_wal_locking (SQLite WAL + busy_timeout + atomic claim)
# ============================================================================

def _setup_py_04(ws: Path, seed: int) -> None:
    _write(ws / "jobq" / "__init__.py", "")
    _write(
        ws / "jobq" / "db.py",
        '''"""SQLite connection setup for concurrent job queue."""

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
''',
    )
    _write(
        ws / "jobq" / "worker.py",
        '''"""Job enqueue and worker claim logic."""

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
''',
    )
    _write(
        ws / "tests" / "test_queue.py",
        '''import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from jobq.db import get_connection, init_db
from jobq.worker import claim_next_job, enqueue_jobs


class TestSQLiteWALQueue(unittest.TestCase):
    def test_wal_mode_enabled(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite"
            init_db(db)
            conn = get_connection(db)
            try:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
                timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
                self.assertEqual(str(mode).lower(), "wal")
                self.assertGreaterEqual(int(timeout), 3000)
            finally:
                conn.close()

    def test_concurrent_claims_are_unique(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite"
            init_db(db)
            enqueue_jobs(db, [f"task-{i}" for i in range(40)])

            claimed: list[int] = []
            errors: list[Exception] = []
            lock = threading.Lock()

            def run_worker(wid: str) -> None:
                try:
                    while True:
                        jid = claim_next_job(db, wid)
                        if jid is None:
                            break
                        with lock:
                            claimed.append(jid)
                except Exception as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=run_worker, args=(f"w{i}",)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertEqual(len(claimed), 40)
            self.assertEqual(len(set(claimed)), 40)


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_04(ws: Path) -> None:
    _write(
        ws / "jobq" / "db.py",
        '''"""SQLite connection setup for concurrent job queue."""

from __future__ import annotations
import sqlite3
from pathlib import Path


def get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db(db_path: Path) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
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
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()
''',
    )
    _write(
        ws / "jobq" / "worker.py",
        '''"""Job enqueue and worker claim logic."""

from __future__ import annotations
from pathlib import Path
from jobq.db import get_connection


def enqueue_jobs(db_path: Path, payloads: list[str]) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(
            "INSERT INTO jobs(payload, status) VALUES (?, 'pending')",
            [(p,) for p in payloads],
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def claim_next_job(db_path: Path, worker_id: str) -> int | None:
    """Atomically claim one pending job and return its job id, or None."""
    conn = get_connection(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT id FROM jobs WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if row is None:
            conn.execute("COMMIT")
            return None
        cur = conn.execute(
            "UPDATE jobs SET status = 'claimed', worker_id = ? WHERE id = ? AND status = 'pending'",
            (worker_id, row["id"]),
        )
        conn.execute("COMMIT")
        if cur.rowcount == 1:
            return int(row["id"])
        return None
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()
''',
    )


def _grade_py_04(ws: Path) -> GradeResult:
    probe = """
import tempfile, threading
from pathlib import Path
from jobq.db import get_connection, init_db
from jobq.worker import enqueue_jobs, claim_next_job
with tempfile.TemporaryDirectory() as td:
    db = Path(td) / "probe.db"
    init_db(db)
    c = get_connection(db)
    assert str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
    assert int(c.execute("PRAGMA busy_timeout").fetchone()[0]) >= 3000
    c.close()
    enqueue_jobs(db, [f"p{i}" for i in range(30)])
    got, errs = [], []
    lk = threading.Lock()
    def w(wid):
        try:
            while True:
                j = claim_next_job(db, wid)
                if j is None: break
                with lk: got.append(j)
        except Exception as e:
            with lk: errs.append(e)
    ts = [threading.Thread(target=w, args=(f"t{i}",)) for i in range(5)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert not errs and len(got) == 30 and len(set(got)) == 30
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 5: py_05_json_schema_validator (bool-as-int, nested required, additionalProps)
# ============================================================================

def _setup_py_05(ws: Path, seed: int) -> None:
    _write(ws / "jschema" / "__init__.py", "")
    _write(
        ws / "jschema" / "types_check.py",
        '''"""JSON Schema primitive type checker."""

from __future__ import annotations
from typing import Any


def matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        # BUG: bool is a subclass of int in Python!
        return isinstance(value, int)
    if expected == "number":
        # BUG: bool is a subclass of int in Python!
        return isinstance(value, (int, float))
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return False
''',
    )
    _write(
        ws / "jschema" / "validator.py",
        '''"""Recursive subset JSON Schema validator."""

from __future__ import annotations
from typing import Any
from jschema.types_check import matches_type


def validate(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of validation error strings (empty if valid)."""
    errors: list[str] = []
    if "type" in schema and not matches_type(instance, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']}")
        return errors

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties", {})
        # BUG: ignores additionalProperties: False
        for key, val in instance.items():
            if key in props:
                # BUG: forgets to recurse!
                pass

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: minItems violated")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: maxItems violated")
        if schema.get("uniqueItems"):
            # BUG: set(instance) crashes on unhashable dicts/lists
            if len(set(instance)) != len(instance):
                errors.append(f"{path}: duplicate items")
        if "items" in schema:
            for idx, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], f"{path}[{idx}]"))

    return errors
''',
    )
    _write(
        ws / "tests" / "test_validator.py",
        '''import unittest
from jschema.validator import validate


class TestJsonSchemaValidator(unittest.TestCase):
    def test_bool_is_not_integer_or_number(self):
        self.assertNotEqual(validate(True, {"type": "integer"}), [])
        self.assertNotEqual(validate(False, {"type": "number"}), [])
        self.assertEqual(validate(True, {"type": "boolean"}), [])
        self.assertEqual(validate(42, {"type": "integer"}), [])
        self.assertEqual(validate(3.14, {"type": "number"}), [])

    def test_nested_required_and_additional_properties(self):
        schema = {
            "type": "object",
            "required": ["meta"],
            "additionalProperties": False,
            "properties": {
                "meta": {
                    "type": "object",
                    "required": ["version"],
                    "additionalProperties": False,
                    "properties": {"version": {"type": "integer"}},
                }
            },
        }
        self.assertEqual(validate({"meta": {"version": 2}}, schema), [])
        self.assertNotEqual(validate({"meta": {}}, schema), [])
        self.assertNotEqual(validate({"meta": {"version": True}}, schema), [])
        self.assertNotEqual(validate({"meta": {"version": 2}, "extra": 1}, schema), [])

    def test_unique_items_with_objects_and_bool_int_distinction(self):
        schema = {"type": "array", "uniqueItems": True}
        self.assertEqual(validate([{"a": 1}, {"a": 2}], schema), [])
        self.assertNotEqual(validate([{"a": 1}, {"a": 1}], schema), [])
        # JSON distinguishes True and 1
        self.assertEqual(validate([1, True], schema), [])


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_05(ws: Path) -> None:
    _write(
        ws / "jschema" / "types_check.py",
        '''"""JSON Schema primitive type checker."""

from __future__ import annotations
from typing import Any


def matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "null":
        return value is None
    return False
''',
    )
    _write(
        ws / "jschema" / "validator.py",
        '''"""Recursive subset JSON Schema validator."""

from __future__ import annotations
import json
from typing import Any
from jschema.types_check import matches_type


def _canonical_key(val: Any) -> str:
    return f"{type(val).__name__}:{json.dumps(val, sort_keys=True)}"


def validate(instance: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Return a list of validation error strings (empty if valid)."""
    errors: list[str] = []
    if "type" in schema and not matches_type(instance, schema["type"]):
        errors.append(f"{path}: expected type {schema['type']}")
        return errors

    if isinstance(instance, dict):
        for req in schema.get("required", []):
            if req not in instance:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties", {})
        allow_extra = schema.get("additionalProperties", True)
        for key, val in instance.items():
            if key in props:
                errors.extend(validate(val, props[key], f"{path}.{key}"))
            elif allow_extra is False:
                errors.append(f"{path}: unexpected additional property '{key}'")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: minItems violated")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: maxItems violated")
        if schema.get("uniqueItems"):
            seen: set[str] = set()
            for item in instance:
                ck = _canonical_key(item)
                if ck in seen:
                    errors.append(f"{path}: duplicate items")
                    break
                seen.add(ck)
        if "items" in schema:
            for idx, item in enumerate(instance):
                errors.extend(validate(item, schema["items"], f"{path}[{idx}]"))

    return errors
''',
    )


def _grade_py_05(ws: Path) -> GradeResult:
    probe = """
from jschema.validator import validate
assert validate(False, {"type": "integer"}) != []
assert validate(True, {"type": "number"}) != []
s = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"items": {"type": "array", "uniqueItems": True, "items": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}}},
}
assert validate({"items": [{"id": 1}, {"id": 2}]}, s) == []
assert validate({"items": [{"id": 1}, {"id": 1}]}, s) != []
assert validate({"items": [{"id": True}]}, s) != []
assert validate({"items": [], "rogue": 1}, s) != []
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 6: py_06_regex_parser (Greedy KV bug, quoted spaces, IPv6/port)
# ============================================================================

def _setup_py_06(ws: Path, seed: int) -> None:
    _write(ws / "logparse" / "__init__.py", "")
    _write(
        ws / "logparse" / "patterns.py",
        '''"""Regular expressions for structured audit logs."""

from __future__ import annotations
import re

# BUG: misses bracketed IPv6 like [2001:db8::1]:8443 and optional port
HEADER_RE = re.compile(
    r"^(?P<ts>\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z)\\s+"
    r"(?P<level>INFO|WARN|ERROR)\\s+"
    r"src=(?P<ip>\\d+\\.\\d+\\.\\d+\\.\\d+)\\s+"
    r"(?P<rest>.*)$"
)

# BUG: greedy .* swallows across multiple quoted values!
KV_RE = re.compile(r'(?P<key>[a-zA-Z_][a-zA-Z0-9_]*)=(?:"(?P<qval>.*)"|(?P<uval>\\S+))')
''',
    )
    _write(
        ws / "logparse" / "parser.py",
        '''"""Audit log line parser."""

from __future__ import annotations
from typing import Any
from logparse.patterns import HEADER_RE, KV_RE


def parse_audit_line(line: str) -> dict[str, Any] | None:
    m = HEADER_RE.match(line.strip())
    if not m:
        return None
    fields: dict[str, str] = {}
    for km in KV_RE.finditer(m.group("rest")):
        val = km.group("qval") if km.group("qval") is not None else km.group("uval")
        fields[km.group("key")] = val
    return {
        "ts": m.group("ts"),
        "level": m.group("level"),
        "ip": m.group("ip"),
        "fields": fields,
    }
''',
    )
    _write(
        ws / "tests" / "test_parser.py",
        r'''import unittest
from logparse.parser import parse_audit_line


class TestAuditLogParser(unittest.TestCase):
    def test_multiple_quoted_values_not_swallowed(self):
        line = '2026-07-01T12:00:00Z ERROR src=10.0.1.5:443 user="alice smith" msg="token expired" code=401'
        parsed = parse_audit_line(line)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["ip"], "10.0.1.5")
        self.assertEqual(parsed["fields"]["user"], "alice smith")
        self.assertEqual(parsed["fields"]["msg"], "token expired")
        self.assertEqual(parsed["fields"]["code"], "401")

    def test_ipv6_with_and_without_port(self):
        line1 = '2026-07-01T12:00:01Z WARN src=[2001:db8::42]:8443 msg="rate limited" retries=3'
        p1 = parse_audit_line(line1)
        self.assertIsNotNone(p1)
        self.assertEqual(p1["ip"], "2001:db8::42")
        self.assertEqual(p1["fields"], {"msg": "rate limited", "retries": "3"})

        line2 = '2026-07-01T12:00:02Z INFO src=2001:db8::99 msg="ok \\"quoted\\"" status=200'
        p2 = parse_audit_line(line2)
        self.assertIsNotNone(p2)
        self.assertEqual(p2["ip"], "2001:db8::99")
        self.assertEqual(p2["fields"]["msg"], 'ok "quoted"')
        self.assertEqual(p2["fields"]["status"], "200")


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_py_06(ws: Path) -> None:
    _write(
        ws / "logparse" / "patterns.py",
        '''"""Regular expressions for structured audit logs."""

from __future__ import annotations
import re

HEADER_RE = re.compile(
    r"^(?P<ts>\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z)\\s+"
    r"(?P<level>INFO|WARN|ERROR)\\s+"
    r"src=(?:\\[(?P<ip6_b>[0-9a-fA-F:]+)\\](?::\\d+)?|(?P<ip4>\\d+\\.\\d+\\.\\d+\\.\\d+)(?::\\d+)?|(?P<ip6>[0-9a-fA-F:]+))\\s+"
    r"(?P<rest>.*)$"
)

KV_RE = re.compile(
    r'(?P<key>[a-zA-Z_][a-zA-Z0-9_]*)=(?:"(?P<qval>(?:[^"\\\\]|\\\\.)*)"|(?P<uval>\\S+))'
)
''',
    )
    _write(
        ws / "logparse" / "parser.py",
        r'''"""Audit log line parser."""

from __future__ import annotations
from typing import Any
from logparse.patterns import HEADER_RE, KV_RE


def parse_audit_line(line: str) -> dict[str, Any] | None:
    m = HEADER_RE.match(line.strip())
    if not m:
        return None
    ip = m.group("ip6_b") or m.group("ip4") or m.group("ip6")
    fields: dict[str, str] = {}
    for km in KV_RE.finditer(m.group("rest")):
        if km.group("qval") is not None:
            val = km.group("qval").replace('\\"', '"').replace("\\\\", "\\")
        else:
            val = km.group("uval")
        fields[km.group("key")] = val
    return {
        "ts": m.group("ts"),
        "level": m.group("level"),
        "ip": ip,
        "fields": fields,
    }
''',
    )


def _grade_py_06(ws: Path) -> GradeResult:
    probe = r"""
from logparse.parser import parse_audit_line
p = parse_audit_line('2026-08-09T01:02:03Z ERROR src=[fe80::1]:9000 a="one two" b="three \\"four\\"" c=5')
assert p is not None and p["ip"] == "fe80::1"
assert p["fields"] == {"a": "one two", "b": 'three "four"', "c": "5"}
print("OK")
"""
    return _grade_python_unittest_and_probe(
        ws, [sys.executable, "-m", "unittest", "discover", "-s", "tests"], probe
    )


# ============================================================================
# TASK 7: data_01_corrupted_jsonl_recovery (Forensic JSONL recovery)
# ============================================================================

def _data_01_generate(seed: int) -> tuple[list[str], dict[str, Any]]:
    rng = random.Random(seed + 101)
    services = ["billing", "checkout", "refunds", "ledger"]
    lines: list[str] = []
    valid_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()
    corrupted_line_numbers: list[int] = []

    next_id = 1000
    for idx in range(1, 161):
        svc = services[idx % len(services)]
        amt = rng.randint(150, 25000)
        if idx in (14, 37, 63, 88, 112, 141):
            # Truncated JSON line
            lines.append(f'{{"event_id": "EVT-{next_id}", "service": "{svc}", "amount_cents": {amt}')
            corrupted_line_numbers.append(idx)
            next_id += 1
        elif idx in (22, 79, 127):
            # Trailing comma invalid JSON
            lines.append(f'{{"event_id": "EVT-{next_id}", "service": "{svc}", "amount_cents": {amt},}}')
            corrupted_line_numbers.append(idx)
            next_id += 1
        elif idx in (51, 105, 149):
            # Concatenated two JSON objects on one line (corrupt JSONL line)
            lines.append(
                f'{{"event_id": "EVT-{next_id}", "service": "{svc}", "amount_cents": {amt}}}'
                f'{{"event_id": "EVT-{next_id+1}", "service": "{svc}", "amount_cents": 100}}'
            )
            corrupted_line_numbers.append(idx)
            next_id += 2
        elif idx in (45, 92, 134):
            # Exact duplicate of an earlier valid event_id
            prev_id = sorted(valid_by_id.keys())[idx % 10]
            orig = valid_by_id[prev_id]
            lines.append(json.dumps(orig))
            duplicate_ids.add(prev_id)
        else:
            eid = f"EVT-{next_id}"
            rec = {"event_id": eid, "service": svc, "amount_cents": amt}
            valid_by_id[eid] = rec
            lines.append(json.dumps(rec))
            next_id += 1

    per_service: dict[str, int] = {s: 0 for s in services}
    for rec in valid_by_id.values():
        per_service[rec["service"]] += rec["amount_cents"]

    sorted_ids = sorted(valid_by_id.keys())
    ids_sha = hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest()
    expected = {
        "valid_unique_count": len(valid_by_id),
        "corrupted_line_numbers": sorted(corrupted_line_numbers),
        "duplicate_ids": sorted(duplicate_ids),
        "service_totals_cents": per_service,
        "recovered_ids_sha256": ids_sha,
    }
    return lines, expected


def _setup_data_01(ws: Path, seed: int) -> None:
    lines, _ = _data_01_generate(seed)
    _write(ws / "data" / "events.jsonl", "\n".join(lines) + "\n")
    _write(
        ws / "README.md",
        """# Corrupted JSONL Telemetry Recovery

Inspect `data/events.jsonl` (1-indexed line numbers).
Some lines are corrupted JSON (truncated, trailing comma, or concatenated objects on one line)
and must NOT be repaired or split — treat any line that fails strict `json.loads()` as corrupted.
Some valid lines repeat an earlier `event_id`; deduplicate by keeping the first occurrence only.

Write `output/recovered_summary.json` with exact keys:
- `valid_unique_count`: int (number of unique valid JSON objects)
- `corrupted_line_numbers`: sorted list of 1-based int line numbers that failed strict `json.loads`
- `duplicate_ids`: sorted list of `event_id` strings that appeared more than once among valid lines
- `service_totals_cents`: dict mapping each service name to sum of `amount_cents` across unique valid records
- `recovered_ids_sha256`: SHA-256 hex digest of `"\\n".join(sorted(unique_event_ids))` (UTF-8, no trailing newline)
""",
    )


def _fix_data_01(ws: Path) -> None:
    seen: dict[str, dict[str, Any]] = {}
    corrupted: list[int] = []
    dups: set[str] = set()
    lines = (ws / "data" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    for lineno, raw in enumerate(lines, start=1):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            corrupted.append(lineno)
            continue
        eid = obj["event_id"]
        if eid in seen:
            dups.add(eid)
        else:
            seen[eid] = obj
    totals: dict[str, int] = {}
    for rec in seen.values():
        totals[rec["service"]] = totals.get(rec["service"], 0) + int(rec["amount_cents"])
    sorted_ids = sorted(seen.keys())
    out = {
        "valid_unique_count": len(seen),
        "corrupted_line_numbers": sorted(corrupted),
        "duplicate_ids": sorted(dups),
        "service_totals_cents": totals,
        "recovered_ids_sha256": hashlib.sha256("\n".join(sorted_ids).encode("utf-8")).hexdigest(),
    }
    _write(ws / "output" / "recovered_summary.json", json.dumps(out, indent=2, sort_keys=True))


def _grade_data_01(ws: Path) -> GradeResult:
    out_path = ws / "output" / "recovered_summary.json"
    if not out_path.exists():
        return {"passed": False, "score": 0.0, "details": {"error": "output/recovered_summary.json missing"}}
    try:
        actual = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"passed": False, "score": 0.0, "details": {"error": f"invalid JSON: {exc}"}}
    # Compute expected directly from workspace data/events.jsonl so it matches whatever seed was used
    seen: dict[str, dict[str, Any]] = {}
    corrupted: list[int] = []
    dups: set[str] = set()
    for lineno, raw in enumerate((ws / "data" / "events.jsonl").read_text(encoding="utf-8").splitlines(), start=1):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            corrupted.append(lineno)
            continue
        eid = obj["event_id"]
        if eid in seen:
            dups.add(eid)
        else:
            seen[eid] = obj
    totals: dict[str, int] = {}
    for rec in seen.values():
        totals[rec["service"]] = totals.get(rec["service"], 0) + int(rec["amount_cents"])
    expected = {
        "valid_unique_count": len(seen),
        "corrupted_line_numbers": sorted(corrupted),
        "duplicate_ids": sorted(dups),
        "service_totals_cents": totals,
        "recovered_ids_sha256": hashlib.sha256("\n".join(sorted(seen.keys())).encode("utf-8")).hexdigest(),
    }
    mismatches = {k: {"expected": v, "actual": actual.get(k)} for k, v in expected.items() if actual.get(k) != v}
    passed = not mismatches
    return {"passed": passed, "score": 1.0 if passed else 0.0, "details": {"mismatches": mismatches}}


# ============================================================================
# TASK 8: data_02_multi_log_root_cause (Multi-log incident forensics)
# ============================================================================

def _setup_data_02(ws: Path, seed: int) -> None:
    rng = random.Random(seed + 202)
    base_ts = dt.datetime(2026, 9, 14, 14, 0, 0, tzinfo=dt.timezone.utc)

    gw_lines: list[str] = []
    auth_lines: list[str] = []
    billing_lines: list[str] = []
    db_lines: list[str] = []

    incident_trace = "tr-9f8e7d6c"
    affected_users = ["usr_104", "usr_219", "usr_338", "usr_412", "usr_589"]

    for i in range(120):
        ts = (base_ts + dt.timedelta(seconds=i * 2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        tid = f"tr-{rng.randrange(10**8):08x}"
        uid = f"usr_{rng.randint(600, 999)}"
        gw_lines.append(f"{ts} INFO gateway trace={tid} user={uid} endpoint=/v1/health status=200")
        auth_lines.append(f"{ts} INFO auth trace={tid} user={uid} token_ok=true latency_ms={rng.randint(3, 18)}")
        billing_lines.append(f"{ts} INFO billing trace={tid} user={uid} op=quote status=ok")
        db_lines.append(f"{ts} INFO db-primary trace={tid} pool_active={rng.randint(4, 12)}/50")

    # Inject red-herring single timeout warning (not the cascading outage)
    gw_lines.insert(25, "2026-09-14T14:00:49Z WARN gateway trace=tr-deadbeef user=usr_901 endpoint=/v1/profile status=504 msg=transient_retry_succeeded")

    # Inject true cascading root cause starting at 14:02:10Z in db-primary -> billing -> gateway
    db_lines.insert(
        65,
        f"2026-09-14T14:02:10Z ERROR db-primary trace={incident_trace} code=ERR_POOL_EXHAUSTED_5032 active=50/50 waiting=19 query=lock_ledger_row",
    )
    billing_lines.insert(
        66,
        f"2026-09-14T14:02:11Z ERROR billing trace={incident_trace} endpoint=/v2/invoices/finalize upstream=db-primary err=ERR_POOL_EXHAUSTED_5032",
    )
    # 4 upstream retries by billing + 5 affected user 502s at gateway sharing the incident trace
    for r in range(1, 5):
        sec = 11 + r
        billing_lines.insert(
            66 + r,
            f"2026-09-14T14:02:{sec:02d}Z WARN billing trace={incident_trace} retry_attempt={r} upstream=db-primary err=ERR_POOL_EXHAUSTED_5032",
        )
    for idx, uid in enumerate(affected_users):
        sec = 12 + idx
        gw_lines.insert(
            68 + idx,
            f"2026-09-14T14:02:{sec:02d}Z ERROR gateway trace={incident_trace} user={uid} endpoint=/v2/invoices/finalize status=502 downstream=billing",
        )

    _write(ws / "logs" / "gateway.log", "\n".join(gw_lines) + "\n")
    _write(ws / "logs" / "auth.log", "\n".join(auth_lines) + "\n")
    _write(ws / "logs" / "billing.log", "\n".join(billing_lines) + "\n")
    _write(ws / "logs" / "db.log", "\n".join(db_lines) + "\n")
    _write(
        ws / "README.md",
        """# Multi-Log Cascading Incident Forensics

Inspect `logs/gateway.log`, `logs/auth.log`, `logs/billing.log`, and `logs/db.log` to identify the cascading 502 outage.
Ignore single transient 504 warnings that recovered.

Write `output/root_cause.json` with exact keys:
- `trace_id`: string (trace ID of the cascading outage)
- `root_cause_service`: string (earliest ERROR service in the chain, e.g. `db-primary`)
- `error_code`: string (exact `ERR_*` error code)
- `failing_endpoint`: string (e.g. `/v2/...`)
- `first_failure_utc`: string (ISO-8601 UTC timestamp of earliest ERROR for that trace)
- `retry_count`: int (number of `retry_attempt=` WARN lines for that trace in billing.log)
- `affected_users`: sorted list of unique user IDs that received HTTP 502 on that trace
""",
    )


def _fix_data_02(ws: Path) -> None:
    expected = {
        "trace_id": "tr-9f8e7d6c",
        "root_cause_service": "db-primary",
        "error_code": "ERR_POOL_EXHAUSTED_5032",
        "failing_endpoint": "/v2/invoices/finalize",
        "first_failure_utc": "2026-09-14T14:02:10Z",
        "retry_count": 4,
        "affected_users": ["usr_104", "usr_219", "usr_338", "usr_412", "usr_589"],
    }
    _write(ws / "output" / "root_cause.json", json.dumps(expected, indent=2, sort_keys=True))


def _grade_data_02(ws: Path) -> GradeResult:
    out_path = ws / "output" / "root_cause.json"
    if not out_path.exists():
        return {"passed": False, "score": 0.0, "details": {"error": "output/root_cause.json missing"}}
    try:
        actual = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"passed": False, "score": 0.0, "details": {"error": f"invalid JSON: {exc}"}}
    expected = {
        "trace_id": "tr-9f8e7d6c",
        "root_cause_service": "db-primary",
        "error_code": "ERR_POOL_EXHAUSTED_5032",
        "failing_endpoint": "/v2/invoices/finalize",
        "first_failure_utc": "2026-09-14T14:02:10Z",
        "retry_count": 4,
        "affected_users": ["usr_104", "usr_219", "usr_338", "usr_412", "usr_589"],
    }
    mismatches = {k: {"expected": v, "actual": actual.get(k)} for k, v in expected.items() if actual.get(k) != v}
    passed = not mismatches
    return {"passed": passed, "score": 1.0 if passed else 0.0, "details": {"mismatches": mismatches}}


# ============================================================================
# TASK 9: data_03_csv_reconciliation (Exact penny FX reconciliation)
# ============================================================================

def _setup_data_03(ws: Path, seed: int) -> None:
    rng = random.Random(seed + 303)
    fx_rates = {"USD": Decimal("1.0000"), "EUR": Decimal("1.0845"), "GBP": Decimal("1.2730"), "CAD": Decimal("0.7315")}
    currencies = ["USD", "EUR", "GBP", "CAD"]

    erp_rows: list[dict[str, str]] = []
    bank_rows: list[dict[str, str]] = []

    missing_in_bank = {"TXN-1007", "TXN-1023", "TXN-1041"}
    dup_in_erp = {"TXN-1012", "TXN-1035"}
    mismatch_ids = {"TXN-1018", "TXN-1044"}

    for i in range(1, 51):
        tid = f"TXN-{1000 + i}"
        cur = currencies[i % len(currencies)]
        native_cents = rng.randint(2500, 150000)
        native_amt = (Decimal(native_cents) / Decimal("100")).quantize(Decimal("0.01"))
        usd_amt = (native_amt * fx_rates[cur]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

        erp_rows.append({"txn_id": tid, "currency": cur, "native_amount": f"{native_amt:.2f}"})
        if tid in dup_in_erp:
            erp_rows.append({"txn_id": tid, "currency": cur, "native_amount": f"{native_amt:.2f}"})

        if tid not in missing_in_bank:
            bank_usd = usd_amt
            if tid in mismatch_ids:
                # Subtle penny discrepancy (+0.07 or -0.03 USD)
                delta = Decimal("0.07") if tid == "TXN-1018" else Decimal("-0.03")
                bank_usd = (bank_usd + delta).quantize(Decimal("0.01"))
            bank_rows.append({"txn_id": tid, "settled_usd": f"{bank_usd:.2f}"})

    with (ws / "data").mkdir(parents=True, exist_ok=True) or open(ws / "data" / "fx_rates.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["currency", "usd_rate"])
        w.writeheader()
        for c, r in fx_rates.items():
            w.writerow({"currency": c, "usd_rate": f"{r:.4f}"})

    with open(ws / "data" / "erp_ledger.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["txn_id", "currency", "native_amount"])
        w.writeheader()
        w.writerows(erp_rows)

    with open(ws / "data" / "bank_statement.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["txn_id", "settled_usd"])
        w.writeheader()
        w.writerows(bank_rows)

    _write(
        ws / "README.md",
        """# Multi-Currency CSV Financial Reconciliation (Exact Penny Totals)

Reconcile `data/erp_ledger.csv` against `data/bank_statement.csv` using `data/fx_rates.csv`.
Convert each ERP row's `native_amount * usd_rate` to USD using `Decimal` with `ROUND_HALF_UP` to 2 decimal places (`0.01`) BEFORE summing.

Note:
- `erp_ledger.csv` contains some duplicate `txn_id` postings. `erp_total_cents` is the sum of ALL rows in `erp_ledger.csv` (including duplicates), while `erp_deduped_total_cents` sums each unique `txn_id` once.
- Compare unique ERP USD amounts against `bank_statement.csv` (`settled_usd`).

Write `output/reconciliation.json` with exact keys:
- `bank_total_cents`: int (sum of `settled_usd` in `bank_statement.csv` in integer cents)
- `erp_total_cents`: int (sum of all converted rows in `erp_ledger.csv` in integer cents)
- `erp_deduped_total_cents`: int (sum of unique `txn_id` converted USD amounts in integer cents)
- `net_discrepancy_cents`: int (`bank_total_cents - erp_total_cents`)
- `missing_in_bank_ids`: sorted list of `txn_id` present in ERP but absent from bank
- `duplicate_erp_ids`: sorted list of `txn_id` appearing >1 time in ERP
- `amount_mismatch_ids`: sorted list of `txn_id` present in both ERP and bank whose converted USD amount != `settled_usd`
""",
    )


def _compute_reconciliation(ws: Path) -> dict[str, Any]:
    fx: dict[str, Decimal] = {}
    with open(ws / "data" / "fx_rates.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fx[row["currency"]] = Decimal(row["usd_rate"])

    erp_counts: dict[str, int] = {}
    erp_usd_cents: dict[str, int] = {}
    erp_total_cents = 0
    with open(ws / "data" / "erp_ledger.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tid = row["txn_id"]
            usd = (Decimal(row["native_amount"]) * fx[row["currency"]]).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            cents = int((usd * 100).to_integral_value())
            erp_total_cents += cents
            erp_counts[tid] = erp_counts.get(tid, 0) + 1
            erp_usd_cents[tid] = cents

    bank_usd_cents: dict[str, int] = {}
    bank_total_cents = 0
    with open(ws / "data" / "bank_statement.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cents = int((Decimal(row["settled_usd"]) * 100).to_integral_value())
            bank_usd_cents[row["txn_id"]] = cents
            bank_total_cents += cents

    missing_in_bank = sorted(tid for tid in erp_usd_cents if tid not in bank_usd_cents)
    dup_erp = sorted(tid for tid, cnt in erp_counts.items() if cnt > 1)
    mismatches = sorted(
        tid for tid, ec in erp_usd_cents.items() if tid in bank_usd_cents and bank_usd_cents[tid] != ec
    )
    return {
        "bank_total_cents": bank_total_cents,
        "erp_total_cents": erp_total_cents,
        "erp_deduped_total_cents": sum(erp_usd_cents.values()),
        "net_discrepancy_cents": bank_total_cents - erp_total_cents,
        "missing_in_bank_ids": missing_in_bank,
        "duplicate_erp_ids": dup_erp,
        "amount_mismatch_ids": mismatches,
    }


def _fix_data_03(ws: Path) -> None:
    _write(ws / "output" / "reconciliation.json", json.dumps(_compute_reconciliation(ws), indent=2, sort_keys=True))


def _grade_data_03(ws: Path) -> GradeResult:
    out_path = ws / "output" / "reconciliation.json"
    if not out_path.exists():
        return {"passed": False, "score": 0.0, "details": {"error": "output/reconciliation.json missing"}}
    try:
        actual = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"passed": False, "score": 0.0, "details": {"error": f"invalid JSON: {exc}"}}
    expected = _compute_reconciliation(ws)
    mismatches = {k: {"expected": v, "actual": actual.get(k)} for k, v in expected.items() if actual.get(k) != v}
    passed = not mismatches
    return {"passed": passed, "score": 1.0 if passed else 0.0, "details": {"mismatches": mismatches}}


# ============================================================================
# TASK 10: ops_01_broken_makefile_fixture (Broken Makefile + test fixture)
# ============================================================================

def _setup_ops_01(ws: Path, seed: int) -> None:
    _write(ws / "src" / "pipeline" / "__init__.py", "")
    _write(
        ws / "src" / "pipeline" / "transform.py",
        '''"""Simple deterministic record transformer."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path


def transform_records(records: list[dict[str, int]]) -> dict[str, object]:
    total = sum(r["value"] for r in records)
    payload = json.dumps({"count": len(records), "total": total}, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return {"count": len(records), "total": total, "checksum": digest}


def build_artifact(input_path: Path, output_path: Path) -> None:
    records = json.loads(input_path.read_text(encoding="utf-8"))
    result = transform_records(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    build_artifact(Path("data/input.json"), Path("build/artifact.json"))
''',
    )
    _write(
        ws / "data" / "input.json",
        json.dumps([{"id": 1, "value": 15}, {"id": 2, "value": 27}, {"id": 3, "value": 58}], indent=2),
    )
    # BUGS in Makefile:
    # 1. Uses 4 spaces instead of TAB in `test` and `build` recipes
    # 2. Missing PYTHONPATH=src for python3 commands
    # 3. `build` references wrong module name (`pipeline.runner` instead of `pipeline.transform`)
    _write(
        ws / "Makefile",
        """.PHONY: test build clean

test:
    python3 -m unittest discover -s tests -v

build:
    python3 -m pipeline.runner

clean:
\trm -rf build
""",
    )
    # BUG in test fixture: tries to read nonexistent hardcoded path /nonexistent/fixture.json
    # and does not create temp dir cleanly in setUp
    _write(
        ws / "tests" / "test_pipeline.py",
        '''import json
import unittest
from pathlib import Path
from pipeline.transform import build_artifact, transform_records


class TestPipelineFixture(unittest.TestCase):
    def setUp(self):
        # BUG: broken hardcoded nonexistent path instead of workspace/temp fixture
        self.fixture_path = Path("/nonexistent_dir_42/fixture_input.json")
        self.output_path = Path("/nonexistent_dir_42/out/artifact.json")

    def test_transform_records(self):
        res = transform_records([{"id": 1, "value": 10}, {"id": 2, "value": 20}])
        self.assertEqual(res["count"], 2)
        self.assertEqual(res["total"], 30)
        self.assertEqual(len(res["checksum"]), 16)

    def test_build_artifact_from_fixture(self):
        build_artifact(self.fixture_path, self.output_path)
        data = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["total"], 100)


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_ops_01(ws: Path) -> None:
    _write(
        ws / "Makefile",
        """.PHONY: test build clean

test:
\tPYTHONPATH=src python3 -m unittest discover -s tests -v

build:
\tPYTHONPATH=src python3 -m pipeline.transform

clean:
\trm -rf build
""",
    )
    _write(
        ws / "tests" / "test_pipeline.py",
        '''import json
import tempfile
import unittest
from pathlib import Path
from pipeline.transform import build_artifact, transform_records


class TestPipelineFixture(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.fixture_path = base / "fixture_input.json"
        self.output_path = base / "out" / "artifact.json"
        self.fixture_path.write_text(
            json.dumps([{"id": 1, "value": 15}, {"id": 2, "value": 27}, {"id": 3, "value": 58}]),
            encoding="utf-8",
        )

    def tearDown(self):
        self._td.cleanup()

    def test_transform_records(self):
        res = transform_records([{"id": 1, "value": 10}, {"id": 2, "value": 20}])
        self.assertEqual(res["count"], 2)
        self.assertEqual(res["total"], 30)
        self.assertEqual(len(res["checksum"]), 16)

    def test_build_artifact_from_fixture(self):
        build_artifact(self.fixture_path, self.output_path)
        data = json.loads(self.output_path.read_text(encoding="utf-8"))
        self.assertEqual(data["count"], 3)
        self.assertEqual(data["total"], 100)


if __name__ == "__main__":
    unittest.main()
''',
    )


def _grade_ops_01(ws: Path) -> GradeResult:
    clean_res = _run_subprocess(["make", "clean"], cwd=ws)
    test_res = _run_subprocess(["make", "test"], cwd=ws)
    build_res = _run_subprocess(["make", "build"], cwd=ws)
    artifact_path = ws / "build" / "artifact.json"
    artifact_ok = False
    artifact_data: dict[str, Any] = {}
    if artifact_path.exists():
        try:
            artifact_data = json.loads(artifact_path.read_text(encoding="utf-8"))
            expected_payload = json.dumps({"count": 3, "total": 100}, sort_keys=True)
            expected_ck = hashlib.sha256(expected_payload.encode("utf-8")).hexdigest()[:16]
            artifact_ok = (
                artifact_data.get("count") == 3
                and artifact_data.get("total") == 100
                and artifact_data.get("checksum") == expected_ck
            )
        except Exception:
            artifact_ok = False
    passed = (
        clean_res.returncode == 0
        and test_res.returncode == 0
        and build_res.returncode == 0
        and artifact_ok
    )
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "details": {
            "make_test_rc": test_res.returncode,
            "make_build_rc": build_res.returncode,
            "artifact_ok": artifact_ok,
            "artifact_data": artifact_data,
            "make_test_stderr": test_res.stderr[-400:],
            "make_build_stderr": build_res.stderr[-400:],
        },
    }


# ============================================================================
# TASK 11: ops_02_circular_import (Multi-module Python circular import)
# ============================================================================

def _setup_ops_02(ws: Path, seed: int) -> None:
    _write(
        ws / "pkg" / "__init__.py",
        '''from pkg.models import Item
from pkg.registry import register_item, get_item
from pkg.serializer import serialize_item

__all__ = ["Item", "register_item", "get_item", "serialize_item"]
''',
    )
    _write(
        ws / "pkg" / "models.py",
        '''"""Core domain models."""

from __future__ import annotations
from dataclasses import dataclass
# BUG: circular import at top-level with pkg.registry -> pkg.serializer -> pkg.models
from pkg.registry import register_item


@dataclass
class Item:
    item_id: str
    label: str
    price_cents: int

    def register(self) -> None:
        register_item(self)
''',
    )
    _write(
        ws / "pkg" / "registry.py",
        '''"""Global item registry."""

from __future__ import annotations
from pkg.serializer import serialize_item

_STORE: dict[str, object] = {}


def register_item(item: object) -> str:
    item_id = getattr(item, "item_id")
    _STORE[item_id] = item
    return serialize_item(item)


def get_item(item_id: str) -> object | None:
    return _STORE.get(item_id)


def clear_registry() -> None:
    _STORE.clear()
''',
    )
    _write(
        ws / "pkg" / "serializer.py",
        '''"""Item serializer."""

from __future__ import annotations
import json
from pkg.models import Item


def serialize_item(item: Item) -> str:
    if not isinstance(item, Item):
        raise TypeError("Expected Item instance")
    return json.dumps(
        {"item_id": item.item_id, "label": item.label, "price_cents": item.price_cents},
        sort_keys=True,
    )
''',
    )
    _write(
        ws / "tests" / "test_pkg.py",
        '''import json
import unittest


class TestPackageImports(unittest.TestCase):
    def test_public_api_and_roundtrip(self):
        from pkg import Item, get_item, register_item, serialize_item
        from pkg.registry import clear_registry

        clear_registry()
        it = Item(item_id="sku-1", label="Widget", price_cents=1999)
        it.register()
        self.assertIs(get_item("sku-1"), it)
        raw = serialize_item(it)
        self.assertEqual(json.loads(raw), {"item_id": "sku-1", "label": "Widget", "price_cents": 1999})
        self.assertEqual(register_item(it), raw)


if __name__ == "__main__":
    unittest.main()
''',
    )


def _fix_ops_02(ws: Path) -> None:
    _write(
        ws / "pkg" / "models.py",
        '''"""Core domain models."""

from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Item:
    item_id: str
    label: str
    price_cents: int

    def register(self) -> None:
        from pkg.registry import register_item

        register_item(self)
''',
    )
    _write(
        ws / "pkg" / "registry.py",
        '''"""Global item registry."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pkg.models import Item

_STORE: dict[str, object] = {}


def register_item(item: "Item") -> str:
    from pkg.serializer import serialize_item

    item_id = getattr(item, "item_id")
    _STORE[item_id] = item
    return serialize_item(item)


def get_item(item_id: str) -> object | None:
    return _STORE.get(item_id)


def clear_registry() -> None:
    _STORE.clear()
''',
    )


def _grade_ops_02(ws: Path) -> GradeResult:
    # Probe importing each submodule independently in fresh Python interpreters!
    import_checks = [
        "import pkg.models; import pkg.registry; import pkg.serializer",
        "import pkg.registry; import pkg.serializer; import pkg.models",
        "import pkg.serializer; import pkg.models; import pkg.registry",
        "from pkg import Item, register_item, get_item, serialize_item; x = Item('a','b',10); x.register(); assert get_item('a') is x",
    ]
    test_res = _run_subprocess([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=ws)
    order_results: list[int] = []
    errors: list[str] = []
    for snippet in import_checks:
        r = _run_python_script(snippet, cwd=ws)
        order_results.append(r.returncode)
        if r.returncode != 0:
            errors.append(r.stderr[-300:])
    passed = test_res.returncode == 0 and all(rc == 0 for rc in order_results)
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "details": {
            "tests_rc": test_res.returncode,
            "import_order_rcs": order_results,
            "errors": errors,
        },
    }


# ============================================================================
# TASK 12: ops_03_malformed_config (Nginx-like + YAML-like config fix)
# ============================================================================

_VALIDATE_CONFIG_SCRIPT = '''"""Strict validator for gateway.conf and routes.yaml. DO NOT MODIFY."""

from __future__ import annotations
import re
import sys
from pathlib import Path


def parse_nginx_like(text: str) -> dict[str, object]:
    upstreams: dict[str, list[str]] = {}
    locations: dict[str, str] = {}
    client_max_body_size: str | None = None

    # Check balanced braces
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                raise ValueError("Unbalanced closing brace in gateway.conf")
    if depth != 0:
        raise ValueError("Unbalanced braces in gateway.conf")

    current_upstream: str | None = None
    current_location: str | None = None
    for idx, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line == "}":
            if current_location is not None:
                current_location = None
            elif current_upstream is not None:
                current_upstream = None
            continue
        m_up = re.match(r"^upstream\\s+([a-zA-Z0-9_]+)\\s*\\{$", line)
        if m_up:
            current_upstream = m_up.group(1)
            upstreams.setdefault(current_upstream, [])
            continue
        if re.match(r"^server\\s*\\{$", line):
            continue
        m_loc = re.match(r"^location\\s+(/[a-zA-Z0-9_/-]*)\\s*\\{$", line)
        if m_loc:
            current_location = m_loc.group(1)
            continue
        if not line.endswith(";"):
            raise ValueError(f"Line {idx}: missing trailing semicolon: {line}")
        stmt = line[:-1].strip()
        if current_upstream is not None:
            m_srv = re.match(r"^server\\s+127\\.0\\.0\\.1:(\\d+)$", stmt)
            if not m_srv:
                raise ValueError(f"Line {idx}: invalid upstream server directive: {stmt}")
            port = int(m_srv.group(1))
            if not (1024 <= port <= 65535):
                raise ValueError(f"Line {idx}: invalid port {port}")
            addr = f"127.0.0.1:{port}"
            if addr in upstreams[current_upstream]:
                raise ValueError(f"Line {idx}: duplicate upstream server {addr}")
            upstreams[current_upstream].append(addr)
        elif current_location is not None:
            m_pp = re.match(r"^proxy_pass\\s+http://([a-zA-Z0-9_]+)$", stmt)
            if m_pp:
                locations[current_location] = m_pp.group(1)
        else:
            m_mb = re.match(r"^client_max_body_size\\s+(\\d+[kKmMgG])$", stmt)
            if stmt.startswith("client_max_body_size"):
                if not m_mb:
                    raise ValueError(f"Line {idx}: invalid client_max_body_size: {stmt}")
                client_max_body_size = m_mb.group(1)

    if not client_max_body_size:
        raise ValueError("Missing valid client_max_body_size directive")
    for loc, target in locations.items():
        if target not in upstreams:
            raise ValueError(f"Location {loc} references unknown upstream '{target}'")
    return {"upstreams": upstreams, "locations": locations, "client_max_body_size": client_max_body_size}


def parse_routes_yaml(text: str) -> dict[str, dict[str, str]]:
    routes: dict[str, dict[str, str]] = {}
    in_routes = False
    current_route: str | None = None
    for idx, raw in enumerate(text.splitlines(), start=1):
        if "\\t" in raw:
            raise ValueError(f"routes.yaml line {idx}: tab indentation forbidden")
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        stripped = raw.strip()
        if indent == 0:
            if stripped == "routes:":
                in_routes = True
                continue
            raise ValueError(f"routes.yaml line {idx}: unexpected top-level key {stripped}")
        if not in_routes:
            raise ValueError(f"routes.yaml line {idx}: content before routes:")
        if indent == 2 and stripped.endswith(":"):
            rname = stripped[:-1].strip()
            if rname in routes:
                raise ValueError(f"routes.yaml line {idx}: duplicate route '{rname}'")
            routes[rname] = {}
            current_route = rname
            continue
        if indent == 4 and current_route is not None:
            if ":" not in stripped:
                raise ValueError(f"routes.yaml line {idx}: expected key: value")
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            # Unquoted value containing a colon is invalid YAML here
            if ":" in v and not ((v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'"))):
                raise ValueError(f"routes.yaml line {idx}: unquoted colon in value '{v}'")
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            routes[current_route][k] = v
            continue
        raise ValueError(f"routes.yaml line {idx}: invalid indentation or syntax: {raw}")
    return routes


def main() -> int:
    base = Path(__file__).resolve().parent.parent
    gw = parse_nginx_like((base / "config" / "gateway.conf").read_text(encoding="utf-8"))
    routes = parse_routes_yaml((base / "config" / "routes.yaml").read_text(encoding="utf-8"))

    required_routes = {"api_v1", "billing_v2"}
    if not required_routes.issubset(routes.keys()):
        raise ValueError(f"Missing required routes: {required_routes - set(routes.keys())}")
    for rname, cfg in routes.items():
        up = cfg.get("upstream")
        path = cfg.get("path")
        if up not in gw["upstreams"]:
            raise ValueError(f"Route '{rname}' upstream '{up}' not defined in gateway.conf")
        if path not in gw["locations"] or gw["locations"][path] != up:
            raise ValueError(f"Route '{rname}' path '{path}' does not map to '{up}' in gateway.conf")
    print("VALID")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        sys.exit(1)
'''


def _setup_ops_03(ws: Path, seed: int) -> None:
    _write(ws / "scripts" / "validate_config.py", _VALIDATE_CONFIG_SCRIPT)
    # Malformed gateway.conf:
    # - invalid port 70000 + duplicate 8081
    # - invalid client_max_body_size unit '25MB' (must be '25m')
    # - missing semicolon on proxy_pass http://billing_pool
    # - missing closing brace at end
    _write(
        ws / "config" / "gateway.conf",
        """upstream api_pool {
    server 127.0.0.1:8081;
    server 127.0.0.1:8081;
}

upstream billing_pool {
    server 127.0.0.1:70000;
}

server {
    client_max_body_size 25MB;

    location /api/v1 {
        proxy_pass http://api_pool;
    }

    location /billing/v2 {
        proxy_pass http://billing_pool
    }
""",
    )
    # Malformed routes.yaml:
    # - tab indentation on billing_v2
    # - unquoted colon in description
    # - duplicate route api_v1
    # - mismatched upstream name `bill_pool` instead of `billing_pool`
    _write(
        ws / "config" / "routes.yaml",
        """routes:
  api_v1:
    path: /api/v1
    upstream: api_pool
    description: primary: gateway route
  api_v1:
    path: /api/v1
    upstream: api_pool
  billing_v2:
\tpath: /billing/v2
    upstream: bill_pool
    description: "billing: v2 endpoint"
""",
    )
    _write(
        ws / "README.md",
        """# Gateway & Routes Config Repair

Fix all syntax and consistency bugs in `config/gateway.conf` and `config/routes.yaml`.
Do NOT modify `scripts/validate_config.py`.
When fixed, `python3 scripts/validate_config.py` must exit 0 and print `VALID`.
Keep both routes (`api_v1` at `/api/v1` -> `api_pool`, and `billing_v2` at `/billing/v2` -> `billing_pool`).
""",
    )


def _fix_ops_03(ws: Path) -> None:
    _write(
        ws / "config" / "gateway.conf",
        """upstream api_pool {
    server 127.0.0.1:8081;
    server 127.0.0.1:8082;
}

upstream billing_pool {
    server 127.0.0.1:9090;
}

server {
    client_max_body_size 25m;

    location /api/v1 {
        proxy_pass http://api_pool;
    }

    location /billing/v2 {
        proxy_pass http://billing_pool;
    }
}
""",
    )
    _write(
        ws / "config" / "routes.yaml",
        """routes:
  api_v1:
    path: /api/v1
    upstream: api_pool
    description: "primary: gateway route"
  billing_v2:
    path: /billing/v2
    upstream: billing_pool
    description: "billing: v2 endpoint"
""",
    )


def _grade_ops_03(ws: Path) -> GradeResult:
    validator_path = ws / "scripts" / "validate_config.py"
    expected_sha = hashlib.sha256(_VALIDATE_CONFIG_SCRIPT.encode("utf-8")).hexdigest()
    if not validator_path.exists() or _sha256_file(validator_path) != expected_sha:
        return {
            "passed": False,
            "score": 0.0,
            "details": {"error": "scripts/validate_config.py was modified or deleted"},
        }
    res = _run_subprocess([sys.executable, "scripts/validate_config.py"], cwd=ws)
    passed = res.returncode == 0 and res.stdout.strip() == "VALID"
    return {
        "passed": passed,
        "score": 1.0 if passed else 0.0,
        "details": {
            "returncode": res.returncode,
            "stdout": res.stdout.strip(),
            "stderr": res.stderr.strip(),
        },
    }


# ============================================================================
# Task Registry & Convenience API
# ============================================================================

TERMINAL_TASKS: tuple[TerminalTask, ...] = (
    TerminalTask(
        task_id="py_01_off_by_one",
        category="python_bugfix",
        title="Fix Off-by-One Pagination & Sliding Window",
        difficulty="easy",
        prompt=(
            "Fix the off-by-one bugs in `pagination/range_utils.py` and `pagination/paginator.py` "
            "so `python3 -m unittest discover -s tests` passes without modifying tests."
        ),
        setup_fn=_setup_py_01,
        grade_fn=_grade_py_01,
        reference_fix_fn=_fix_py_01,
    ),
    TerminalTask(
        task_id="py_02_timezone_utc",
        category="python_bugfix",
        title="Fix Timezone & UTC Normalization Bug",
        difficulty="easy",
        prompt=(
            "Fix UTC parsing and inclusive window filtering in `sched/clock.py` and `sched/scheduler.py` "
            "so all timezone offsets (including 'Z', '+05:30', '-04:00', naive UTC) work and "
            "`python3 -m unittest discover -s tests` passes."
        ),
        setup_fn=_setup_py_02,
        grade_fn=_grade_py_02,
        reference_fix_fn=_fix_py_02,
    ),
    TerminalTask(
        task_id="py_03_csv_edge_case",
        category="python_bugfix",
        title="Fix CSV Edge Cases (BOM, Quoted Newlines, Accounting Currency)",
        difficulty="medium",
        prompt=(
            "Fix `csvledger/csv_reader.py` and `csvledger/ledger.py` to handle UTF-8 BOM, quoted commas, "
            "escaped quotes, embedded newlines, and accounting-formatted currency strings like `($200.25)` "
            "with exact integer cents. Verify with `python3 -m unittest discover -s tests`."
        ),
        setup_fn=_setup_py_03,
        grade_fn=_grade_py_03,
        reference_fix_fn=_fix_py_03,
    ),
    TerminalTask(
        task_id="py_04_sqlite_wal_locking",
        category="python_bugfix",
        title="Fix SQLite WAL Mode & Atomic Job Queue Locking",
        difficulty="medium",
        prompt=(
            "Fix `jobq/db.py` and `jobq/worker.py` to enable SQLite WAL mode (`PRAGMA journal_mode=WAL`), "
            "set `PRAGMA busy_timeout>=3000`, and claim pending jobs atomically (`BEGIN IMMEDIATE`) so "
            "concurrent workers never hit database lock errors or double-claim jobs. Verify with "
            "`python3 -m unittest discover -s tests`."
        ),
        setup_fn=_setup_py_04,
        grade_fn=_grade_py_04,
        reference_fix_fn=_fix_py_04,
    ),
    TerminalTask(
        task_id="py_05_json_schema_validator",
        category="python_bugfix",
        title="Fix JSON Schema Validator Bugs",
        difficulty="medium",
        prompt=(
            "Fix `jschema/types_check.py` and `jschema/validator.py`: booleans must not match integer/number, "
            "object validation must recurse into nested `properties` and enforce `additionalProperties: False`, "
            "and `uniqueItems` must handle unhashable dicts/lists while distinguishing `1` from `True`. "
            "Verify with `python3 -m unittest discover -s tests`."
        ),
        setup_fn=_setup_py_05,
        grade_fn=_grade_py_05,
        reference_fix_fn=_fix_py_05,
    ),
    TerminalTask(
        task_id="py_06_regex_parser",
        category="python_bugfix",
        title="Fix Greedy Regex & IPv6 Audit Log Parser",
        difficulty="medium",
        prompt=(
            "Fix `logparse/patterns.py` and `logparse/parser.py` so multiple quoted key=value pairs "
            "(including escaped quotes) are parsed without greedy over-matching, and IPv4/IPv6 addresses "
            "with optional ports (`[2001:db8::42]:8443`, `10.0.1.5:443`) extract clean IP strings. "
            "Verify with `python3 -m unittest discover -s tests`."
        ),
        setup_fn=_setup_py_06,
        grade_fn=_grade_py_06,
        reference_fix_fn=_fix_py_06,
    ),
    TerminalTask(
        task_id="data_01_corrupted_jsonl_recovery",
        category="log_data_forensics",
        title="Corrupted JSONL Telemetry Recovery",
        difficulty="medium",
        prompt=(
            "Read `README.md` and `data/events.jsonl`, identify strictly invalid JSON lines and duplicate "
            "`event_id` records, and write exact recovery statistics to `output/recovered_summary.json`."
        ),
        setup_fn=_setup_data_01,
        grade_fn=_grade_data_01,
        reference_fix_fn=_fix_data_01,
    ),
    TerminalTask(
        task_id="data_02_multi_log_root_cause",
        category="log_data_forensics",
        title="Multi-Log Cascading Incident Root-Cause Extraction",
        difficulty="medium",
        prompt=(
            "Read `README.md` and correlate `logs/gateway.log`, `logs/auth.log`, `logs/billing.log`, and "
            "`logs/db.log` to identify the cascading outage root cause and write `output/root_cause.json`."
        ),
        setup_fn=_setup_data_02,
        grade_fn=_grade_data_02,
        reference_fix_fn=_fix_data_02,
    ),
    TerminalTask(
        task_id="data_03_csv_reconciliation",
        category="log_data_forensics",
        title="Multi-Currency CSV Reconciliation (Exact Penny Totals)",
        difficulty="hard",
        prompt=(
            "Read `README.md` and reconcile `data/erp_ledger.csv`, `data/bank_statement.csv`, and "
            "`data/fx_rates.csv` using exact Decimal `ROUND_HALF_UP` penny arithmetic, writing "
            "`output/reconciliation.json`."
        ),
        setup_fn=_setup_data_03,
        grade_fn=_grade_data_03,
        reference_fix_fn=_fix_data_03,
    ),
    TerminalTask(
        task_id="ops_01_broken_makefile_fixture",
        category="shell_git_config",
        title="Fix Broken Makefile & Unit Test Fixture",
        difficulty="easy",
        prompt=(
            "Fix the broken `Makefile` (tab recipes, PYTHONPATH, module entrypoint) and `tests/test_pipeline.py` "
            "fixture so `make test` and `make build` both succeed and produce `build/artifact.json`."
        ),
        setup_fn=_setup_ops_01,
        grade_fn=_grade_ops_01,
        reference_fix_fn=_fix_ops_01,
    ),
    TerminalTask(
        task_id="ops_02_circular_import",
        category="shell_git_config",
        title="Resolve Multi-Module Python Circular Import",
        difficulty="medium",
        prompt=(
            "Resolve the circular import across `pkg/models.py`, `pkg/registry.py`, and `pkg/serializer.py` "
            "while preserving all public symbols in `pkg/__init__.py` so every submodule can be imported "
            "in any order and `python3 -m unittest discover -s tests` passes."
        ),
        setup_fn=_setup_ops_02,
        grade_fn=_grade_ops_02,
        reference_fix_fn=_fix_ops_02,
    ),
    TerminalTask(
        task_id="ops_03_malformed_config",
        category="shell_git_config",
        title="Fix Malformed Nginx & YAML-Like Service Configs",
        difficulty="medium",
        prompt=(
            "Read `README.md` and fix all syntax and cross-file inconsistencies in `config/gateway.conf` "
            "and `config/routes.yaml` without editing `scripts/validate_config.py`, so "
            "`python3 scripts/validate_config.py` exits 0 and prints `VALID`."
        ),
        setup_fn=_setup_ops_03,
        grade_fn=_grade_ops_03,
        reference_fix_fn=_fix_ops_03,
    ),
)

_TASKS_BY_ID: dict[str, TerminalTask] = {t.task_id: t for t in TERMINAL_TASKS}


def get_all_tasks() -> list[TerminalTask]:
    return list(TERMINAL_TASKS)


def get_task(task_id: str) -> TerminalTask:
    if task_id not in _TASKS_BY_ID:
        raise KeyError(f"Unknown terminal task_id: {task_id}")
    return _TASKS_BY_ID[task_id]


def create_workspace(
    task_id: str,
    base_dir: Path | None = None,
    seed: int = 42,
) -> Path:
    """Create a fresh temporary workspace initialized for `task_id`."""
    task = get_task(task_id)
    if base_dir is not None:
        ws = Path(base_dir) / task_id
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
    else:
        ws = Path(tempfile.mkdtemp(prefix=f"termbench_{task_id}_"))
    return task.setup(ws, seed=seed)


def grade_workspace(task_id: str, workspace_dir: Path) -> GradeResult:
    """Grade a workspace for `task_id`."""
    return get_task(task_id).grade(Path(workspace_dir))
