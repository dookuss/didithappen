"""Unit tests for offline ModernBERT backend, lossless O(log N) ContractBlackboard,
deterministic ledger invariants, and typed slot-filling compiler (zero external network/GPU)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from harness.rulebook import DocumentCorpus, run_rulebook_audit, validate_rulebook
from harness.rulebook_creator import (
    AtomicClause,
    ContractBlackboard,
    OllamaGenerateClient,
    _compile_typed_slots_to_rules,
    _synthesize_ledger_invariants,
    profile_ledger_sqlite,
)
from harness.system1 import ModernBertLocalBackend, System1Client


class OfflineBlackboardAndInvariantsTests(unittest.TestCase):
    def _make_sample_ledger(self, tmp: Path) -> Path:
        db = tmp / "ledger.sqlite"
        conn = sqlite3.connect(db)
        conn.execute(
            """
            CREATE TABLE invoices (
                invoice_id TEXT,
                vendor_name TEXT,
                invoice_number TEXT,
                invoice_date TEXT,
                subtotal_usd REAL,
                tax_usd REAL,
                billed_total_usd REAL,
                markup_pct REAL,
                description TEXT
            )
            """
        )
        rows = []
        for i in range(1, 31):
            sub = 1000.0 + i * 50.0
            tax = round(sub * 0.08, 2)
            tot = round(sub + tax, 2)
            mk = 5.0
            if i == 10:
                tot = round(sub + tax + 425.0, 2)  # Arithmetic rollup trap
            if i == 15:
                mk = 14.5  # Markup cap trap (>10%)
            rows.append((f"INV-{i:03d}", f"Vendor {i}", f"VNUM-{i:03d}", f"2026-01-{(i % 28) + 1:02d}", sub, tax, tot, mk, "Field concrete work"))
        # Add 1 duplicate invoice trap
        rows.append(("INV-031", "Vendor 5", "VNUM-005", "2026-01-08", 1250.0, 100.0, 1350.0, 5.0, "Field concrete work"))
        conn.executemany("INSERT INTO invoices VALUES (?,?,?,?,?,?,?,?,?)", rows)

        conn.execute(
            """
            CREATE TABLE claims (
                claim_id TEXT,
                event_date TEXT,
                notice_date TEXT,
                claim_amount_usd REAL
            )
            """
        )
        c_rows = []
        for i in range(1, 31):
            # 29 compliant claims (5 days), 1 late claim (45 days > 21 days)
            ev = "2026-02-01"
            nd = "2026-03-18" if i == 7 else "2026-02-06"
            c_rows.append((f"CLM-{i:03d}", ev, nd, 5000.0 + i * 100.0))
        conn.executemany("INSERT INTO claims VALUES (?,?,?,?)", c_rows)
        conn.commit()
        conn.close()
        return db

    def test_contract_blackboard_resolves_cross_references_losslessly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pages_path = Path(td) / "contract_pages.json"
            pages = [
                {"page": 1, "text": "Article 1. Definitions\n1.1 Direct Cost means actual field labor and materials."},
                {"page": 2, "text": "Article 2. Fees\n2.1 Markup Cap is capped at 10% as defined in Section 7.4 and Amendment 1."},
                {"page": 7, "text": "Section 7.4 Markup Limit\nContractor markup shall not exceed 10.0% of verified Direct Cost."},
                {"page": 12, "text": "Amendment 1\nNotwithstanding Section 7.4, subcontractor markup is further capped at 8.0%."},
            ]
            pages_path.write_text(json.dumps({"doc_id": "test_contract.pdf", "pages": pages}), encoding="utf-8")
            corpus = DocumentCorpus.load(pages_path)
            bb = ContractBlackboard(corpus)
            try:
                ctx = bb.resolve_cross_refs("test_contract.pdf", pages[1]["text"], {2})
                self.assertIn("BLACKBOARD LOSSLESS CROSS-REF CONTEXT", ctx)
                self.assertTrue("Section 7.4" in ctx or "Amendment 1" in ctx)
                self.assertIn("12", str(bb.amendment_pages.get("test_contract.pdf")))
            finally:
                bb.close()

    def test_synthesize_ledger_invariants_discovers_dup_and_math_equation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = self._make_sample_ledger(tmp)
            pages_path = tmp / "contract.json"
            quote = "All invoices shall be mathematically accurate and non-duplicate."
            pages_path.write_text(
                json.dumps({"doc_id": "contract.pdf", "pages": [{"page": 1, "text": f"Section 4.1 Billing. {quote}"}]}),
                encoding="utf-8",
            )
            profile = profile_ledger_sqlite(db)
            clause = AtomicClause(
                clause_id="BILLING_ACCURACY",
                doc="contract.pdf",
                clause_ref="Section 4.1",
                title="Billing Accuracy",
                obligation_type="audit_or_duplicate",
                pages=[1],
                verbatim_quote=quote,
                plain_english_rule="Invoices must not be duplicated or miscalculated.",
                citation_verified=True,
            )
            inv_rules = _synthesize_ledger_invariants(
                ledger_db=db,
                ledger_profile=profile,
                primary_tables=["invoices", "claims"],
                clauses=[clause],
                existing_rules=[],
                contract_doc="contract.pdf",
            )
            ctypes = {r["check_type"] for r in inv_rules}
            self.assertIn("duplicate_detector", ctypes)
            self.assertIn("sql_assertion", ctypes)

            rb = {
                "schema_version": "1.0",
                "rulebook_id": "test_inv",
                "domain": "test",
                "title": "Test Invariants",
                "contract_doc": "contract.pdf",
                "rules": inv_rules,
            }
            self.assertEqual(validate_rulebook(rb, ledger_db=db), [])
            rep = run_rulebook_audit(rb, db, docs_path=pages_path, s1_backend="heuristic")
            caught_ids = {f.record_id for f in rep.findings}
            self.assertIn("INV-010", caught_ids)  # Arithmetic rollup trap
            self.assertIn("INV-031", caught_ids)  # Duplicate invoice trap
            self.assertEqual(len(caught_ids), 2)  # Zero false positives!

    def test_typed_slots_compiler_handles_caps_and_inverted_dates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = self._make_sample_ledger(tmp)
            pages_path = tmp / "contract.json"
            q1 = "Markup shall not exceed 10% on any invoice."
            q2 = "Written notice of any claim must be submitted within 21 days of the event."
            pages_path.write_text(
                json.dumps({"doc_id": "contract.pdf", "pages": [{"page": 1, "text": f"{q1}\n{q2}"}]}),
                encoding="utf-8",
            )
            profile = profile_ledger_sqlite(db)
            clauses = [
                AtomicClause("MK_CAP", "contract.pdf", "Sec 2", "Markup Cap", "numeric_cap_or_formula", [1], q1, q1, citation_verified=True),
                AtomicClause("CLM_21D", "contract.pdf", "Sec 3", "21-Day Notice", "deadline_or_notice", [1], q2, q2, citation_verified=True),
            ]
            # Deliberately pass INVERTED earlier/later dates for CLM_21D to verify auto-inversion recovery!
            mappings = [
                {"clause_id": "MK_CAP", "template": "numeric_cap", "table": "invoices", "value_col": "markup_pct", "max_value": 10.0, "exposure_col": "billed_total_usd"},
                {"clause_id": "CLM_21D", "template": "date_deadline", "table": "claims", "earlier_date_col": "notice_date", "later_date_col": "event_date", "max_days": 21, "exposure_col": "claim_amount_usd"},
            ]
            rules, unmapped = _compile_typed_slots_to_rules(mappings, clauses, profile, db, "contract.pdf")
            self.assertEqual(len(rules), 2)
            self.assertEqual(len(unmapped), 0)
            rb = {
                "schema_version": "1.0",
                "rulebook_id": "test_slots",
                "domain": "test",
                "title": "Test Slots",
                "contract_doc": "contract.pdf",
                "rules": rules,
            }
            self.assertEqual(validate_rulebook(rb, ledger_db=db), [])
            rep = run_rulebook_audit(rb, db, docs_path=pages_path, s1_backend="heuristic")
            caught_ids = {f.record_id for f in rep.findings}
            self.assertEqual(caught_ids, {"INV-015", "CLM-007"})  # Exact 2/2 traps, 0 FPs!

    def test_modernbert_backend_and_ollama_client_init(self) -> None:
        s1 = System1Client(backend="modernbert", base_url="/nonexistent/path")
        self.assertIsInstance(s1.backend, ModernBertLocalBackend)
        self.assertEqual(s1.backend.health()["status"], "missing_model")
        oll = OllamaGenerateClient(model="ollama:qwen2.5-coder:7b")
        self.assertEqual(oll.model, "qwen2.5-coder:7b")
        self.assertEqual(oll.cost_usd, 0.0)


if __name__ == "__main__":
    unittest.main()
