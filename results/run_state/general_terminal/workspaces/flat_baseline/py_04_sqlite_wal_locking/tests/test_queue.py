import sqlite3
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
