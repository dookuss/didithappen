"""Unit tests for Declarative Rulebook Audit Engine & Clickable Proof Packet Renderer."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import unittest
from typing import Any, Sequence

from harness.proof_packet import render_proof_packet
from harness.rulebook import (
    BUCKET_HIGH_CONFIDENCE,
    BUCKET_NEEDS_REVIEW,
    ContractCitation,
    DocumentCorpus,
    _minimal_yaml_load,
    load_rulebook,
    run_rulebook_audit,
)
from harness.system1 import System1Backend, System1Client
from harness.tree_memory import TreeMemory


class MockDecision2Backend(System1Backend):
    """Deterministic mocked System-1 backend mimicking Gemini Decision 2 responses."""

    name = "gemini_decision_2"
    model = "gemini-decision-2"

    def __init__(
        self,
        noul_probs: dict[str, float] | None = None,
        choice_map: dict[str, dict[str, float]] | None = None,
        tokens_per_item: int = 120,
        backend_name: str = "gemini_decision_2",
    ) -> None:
        self.name = backend_name
        self.model = "gemini-decision-2" if backend_name == "gemini_decision_2" else "english"
        self.noul_probs = noul_probs or {}
        self.choice_map = choice_map or {}
        self.tokens_per_item = tokens_per_item
        self.seen_states: list[str] = []

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        self.seen_states.append(state)
        answers: dict[str, Any] = {}
        for qname, spec in questions.items():
            qtype = spec.get("type")
            if qtype == "noul":
                prob = 0.05
                for key, val in self.noul_probs.items():
                    if key in state:
                        prob = val
                        break
                answers[qname] = {
                    "type": "noul",
                    "noul": prob,
                    "confidence": max(prob, 1.0 - prob),
                }
            elif qtype == "choice":
                probs = {"reimbursable": 0.92, "non_reimbursable": 0.08}
                for key, pdict in self.choice_map.items():
                    if key in state:
                        probs = dict(pdict)
                        break
                best = max(probs, key=lambda k: probs[k])
                answers[qname] = {
                    "type": "choice",
                    "choice": best,
                    "probabilities": probs,
                    "confidence": probs[best],
                    "answer_confidence": probs[best],
                }
        return {
            "model": self.model,
            "answers": answers,
            "usage": {"input_tokens": self.tokens_per_item, "output_tokens": 0},
        }

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        return [self.query(s, questions) for s in states]


def _create_sample_ledger(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lease_charges (
            id TEXT PRIMARY KEY,
            tenant TEXT,
            charge_type TEXT,
            billed_usd REAL,
            cap_usd REAL,
            _source_file TEXT,
            _source_row INTEGER
        );
        INSERT INTO lease_charges VALUES
            ('CHG-001', 'Acme Retail', 'CAM_ADMIN_FEE', 18500.00, 12000.00, 'cam_2025.csv', 12),
            ('CHG-002', 'Acme Retail', 'CAM_ADMIN_FEE', 9500.00, 12000.00, 'cam_2025.csv', 13),
            ('CHG-003', 'Beta Office', 'CAM_ADMIN_FEE', 15250.50, 10000.00, 'cam_2025.csv', 14);

        CREATE TABLE _entity_clusters (
            raw_name TEXT,
            canonical_name TEXT
        );
        INSERT INTO _entity_clusters VALUES
            ('Summit HVAC LLC', 'summit hvac'),
            ('SUMMIT HVAC SERVICES INC.', 'summit hvac');

        CREATE TABLE ap_invoices (
            invoice_id TEXT PRIMARY KEY,
            vendor TEXT,
            invoice_number TEXT,
            invoice_date TEXT,
            amount_usd REAL,
            description TEXT,
            _source_file TEXT,
            _source_row INTEGER
        );
        INSERT INTO ap_invoices VALUES
            ('AP-100', 'Apex Roofing Inc', 'INV-9001', '2025-03-01', 4200.00, 'Roof membrane repair south wing', 'ap_q1.csv', 2),
            ('AP-101', 'Apex Roofing, LLC', 'INV-9001', '2025-03-08', 4200.00, 'Roof membrane repair south wing', 'ap_q1.csv', 9),
            ('AP-102', 'Summit HVAC LLC', 'SH-4410', '2025-04-02', 1750.00, 'Chiller condenser coil cleaning building B', 'ap_q1.csv', 15),
            ('AP-103', 'SUMMIT HVAC SERVICES INC.', 'SH-4410A', '2025-04-09', 1750.00, 'Chiller condenser coil cleaning building B', 'ap_q1.csv', 22),
            ('AP-104', 'Apex Roofing Inc', 'INV-9550', '2025-06-20', 4200.00, 'Unrelated summer inspection', 'ap_q2.csv', 4);

        CREATE TABLE trade_line_items (
            line_id TEXT PRIMARY KEY,
            cost_code TEXT,
            vendor TEXT,
            description TEXT,
            amount_usd REAL,
            _source_file TEXT,
            _source_row INTEGER
        );
        INSERT INTO trade_line_items VALUES
            ('LI-01', '03-300', 'Metro Concrete', 'Project manager corporate vehicle lease & cell phone stipend', 6400.00, 'payapp_04.csv', 31),
            ('LI-02', '03-300', 'Metro Concrete', 'Temporary jobsite safety fencing and signage coordination', 2100.00, 'payapp_04.csv', 32),
            ('LI-03', '03-300', 'Metro Concrete', 'Ready-mix 4000 PSI structural slab concrete pour </script><img onerror=alert(1)>', 38000.00, 'payapp_04.csv', 33);

        CREATE TABLE site_events (
            log_id TEXT PRIMARY KEY,
            related_ref TEXT,
            event_date TEXT,
            notes TEXT
        );
        INSERT INTO site_events VALUES
            ('LOG-1', 'CLM-201', '2025-05-01', 'Unforeseen buried utility discovered on east trench'),
            ('LOG-2', 'CLM-201', '2025-05-05', 'Follow-up survey of buried utility'),
            ('LOG-3', 'CLM-202', '2025-05-10', 'Minor rainfall delay noted');

        CREATE TABLE contractor_claims (
            claim_id TEXT PRIMARY KEY,
            ref_code TEXT,
            notice_date TEXT,
            claimed_usd REAL,
            approved_base_usd REAL,
            _source_file TEXT,
            _source_row INTEGER
        );
        INSERT INTO contractor_claims VALUES
            ('C-201', 'CLM-201', '2025-06-05', 25000.00, 5000.00, 'claims_register.csv', 5),
            ('C-202', 'CLM-202', '2025-05-18', 8000.00, 0.00, 'claims_register.csv', 6);
        """
    )
    conn.commit()
    conn.close()


def _create_sample_docs_json(json_path: Path) -> None:
    payload = {
        "document_title": "master_agreement.pdf",
        "pages": [
            {
                "page_number": 1,
                "text": (
                    "Article 4. Operating Expenses and CAM Caps.\n"
                    "Section 4.2(b) Administrative Fee Cap: Landlord shall not charge Tenant an "
                    "administrative management fee exceeding the annual CAM cap stated in Exhibit B."
                ),
            },
            {
                "page_number": 2,
                "text": (
                    "Article 7. Billing Integrity and Reimbursable Trade Costs.\n"
                    "Section 7.1 Duplicate Invoices: Vendor shall not submit duplicate or split "
                    "invoices for the same scope of work.\n"
                    "Section 7.4 General Conditions Exclusion: Home office overhead, corporate "
                    "vehicle leases, and management stipends are strictly excluded from direct trade cost codes."
                ),
            },
            {
                "page_number": 3,
                "text": (
                    "Article 11. Claims and Written Notice Deadlines.\n"
                    "Section 11.3 Twenty-One Day Notice Bar: Any claim for additional compensation "
                    "must be supported by written notice delivered within twenty-one (21) calendar days "
                    "of the initial triggering site event, or the excess claim is permanently waived."
                ),
            },
        ],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class TestRulebookAndProofPacket(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.ledger_db = self.tmp_dir / "ingested_ledger.sqlite"
        self.docs_json = self.tmp_dir / "documents_pages.json"
        _create_sample_ledger(self.ledger_db)
        _create_sample_docs_json(self.docs_json)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_full_rulebook_dict(self) -> dict[str, Any]:
        return {
            "rulebook_id": "general_audit_v1",
            "domain": "commercial_lease_and_construction",
            "title": "Q2 Commercial & Trade Audit",
            "description": "End-to-end declarative audit across CAM caps, AP duplicates, GC creep, and notice deadlines.",
            "contract_doc": "master_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-CAM-CAP",
                    "category": "cam_overcharge",
                    "title": "CAM Administrative Fee Exceeds Cap",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [1],
                        "clause_ref": "Section 4.2(b)",
                        "verbatim_quote": "Landlord shall not charge Tenant an administrative management fee exceeding the annual CAM cap",
                    },
                    "source_table": "lease_charges",
                    "sql": (
                        "SELECT id AS record_id, "
                        "ROUND(billed_usd - cap_usd, 2) AS overcharge_usd, "
                        "printf('billed ($%.2f) - cap ($%.2f) = $%.2f', billed_usd, cap_usd, billed_usd - cap_usd) AS formula, "
                        "printf('%s billed $%.2f vs cap $%.2f', tenant, billed_usd, cap_usd) AS summary, "
                        "_source_file, _source_row, tenant, charge_type, billed_usd, cap_usd "
                        "FROM lease_charges WHERE billed_usd > cap_usd"
                    ),
                },
                {
                    "rule_id": "R-AP-DUP",
                    "category": "duplicate_billing",
                    "title": "Exact & Near-Duplicate Vendor Invoices",
                    "severity": "high",
                    "check_type": "duplicate_detector",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [2],
                        "clause_ref": "Section 7.1",
                        "verbatim_quote": "Vendor shall not submit duplicate or split invoices for the same scope of work",
                    },
                    "table": "ap_invoices",
                    "id_col": "invoice_id",
                    "vendor_col": "vendor",
                    "amount_col": "amount_usd",
                    "date_col": "invoice_date",
                    "invoice_col": "invoice_number",
                    "description_col": "description",
                    "amount_tolerance_usd": 0.01,
                    "date_window_days": 30,
                    "fuzzy_threshold": 0.80,
                    "high_threshold": 0.90,
                },
                {
                    "rule_id": "R-GC-CREEP",
                    "category": "gc_creep",
                    "title": "General Conditions Creep in Trade Cost Codes",
                    "severity": "medium",
                    "check_type": "s1_semantic_filter",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [2],
                        "clause_ref": "Section 7.4",
                        "verbatim_quote": "Home office overhead, corporate vehicle leases, and management stipends are strictly excluded",
                    },
                    "table": "trade_line_items",
                    "candidate_sql": "SELECT rowid AS _rowid, * FROM trade_line_items WHERE cost_code = '03-300'",
                    "id_col": "line_id",
                    "amount_col": "amount_usd",
                    "s1_mode": "noul",
                    "statement": "This line item billed to a direct trade cost code is actually non-reimbursable General Conditions or home office overhead.",
                    "high_threshold": 0.85,
                    "review_threshold": 0.35,
                },
                {
                    "rule_id": "R-NOTICE-21D",
                    "category": "expired_notice",
                    "title": "Late Written Notice Exceeding 21-Day Contractual Bar",
                    "severity": "high",
                    "check_type": "cross_table_deadline",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [3],
                        "clause_ref": "Section 11.3",
                        "verbatim_quote": "written notice delivered within twenty-one (21) calendar days of the initial triggering site event",
                    },
                    "left_table": "contractor_claims",
                    "right_table": "site_events",
                    "left_join_col": "ref_code",
                    "right_join_col": "related_ref",
                    "left_date_col": "notice_date",
                    "right_date_col": "event_date",
                    "id_col": "claim_id",
                    "exposure_col": "claimed_usd",
                    "offset_col": "approved_base_usd",
                    "max_days": 21,
                    "aggregate_right": "earliest",
                },
            ],
        }

    def test_all_four_rule_primitives_and_three_bucket_triage(self) -> None:
        rb_path = self.tmp_dir / "rulebook.json"
        rb_path.write_text(json.dumps(self._build_full_rulebook_dict(), indent=2), encoding="utf-8")

        mock_backend = MockDecision2Backend(
            noul_probs={
                "LI-01": 0.94,  # HIGH_CONFIDENCE (>= 0.85)
                "LI-02": 0.62,  # NEEDS_REVIEW (0.35 - 0.85)
                "LI-03": 0.12,  # CLEAN (< 0.35)
            },
            tokens_per_item=250,
        )
        client = System1Client(backend=mock_backend)

        report = run_rulebook_audit(
            rulebook_path=rb_path,
            ledger_db=self.ledger_db,
            docs_path=self.docs_json,
            s1_client=client,
        )

        # Verify all 4 rules ran without error and all citations verified against PDF JSON
        self.assertEqual(len(report.rule_summaries), 4)
        self.assertEqual(report.unverified_citations_count, 0)
        for rs in report.rule_summaries:
            self.assertIsNone(rs.error, f"Rule {rs.rule_id} errored: {rs.error}")
            self.assertTrue(rs.citation_verified, f"Rule {rs.rule_id} citation failed: {rs.citation_warning}")

        by_rule = {rs.rule_id: rs for rs in report.rule_summaries}

        # 1. sql_assertion: CHG-001 ($6,500) + CHG-003 ($5,250.50) = $11,750.50; CHG-002 clean
        self.assertEqual(by_rule["R-CAM-CAP"].rows_scanned, 3)
        self.assertEqual(by_rule["R-CAM-CAP"].high_confidence_count, 2)
        self.assertEqual(by_rule["R-CAM-CAP"].clean_count, 1)
        self.assertAlmostEqual(by_rule["R-CAM-CAP"].high_confidence_exposure_usd, 11750.50, places=2)

        # 2. duplicate_detector: AP-101 duplicates AP-100 ($4,200 exact) AND AP-103 duplicates AP-102 ($1,750 via _entity_clusters)
        # AP-104 is outside 30-day window -> clean!
        self.assertEqual(by_rule["R-AP-DUP"].rows_scanned, 5)
        dup_findings = [f for f in report.findings if f.rule_id == "R-AP-DUP"]
        self.assertEqual({f.record_id for f in dup_findings}, {"AP-101", "AP-103"})
        self.assertAlmostEqual(sum(f.overcharge_usd for f in dup_findings), 5950.00, places=2)
        ap103 = next(f for f in dup_findings if f.record_id == "AP-103")
        self.assertIn("_entity_clusters", ap103.formula)

        # 3. s1_semantic_filter: 3-bucket triage (1 HIGH_CONFIDENCE, 1 NEEDS_REVIEW, 1 CLEAN)
        gc_sum = by_rule["R-GC-CREEP"]
        self.assertEqual(gc_sum.rows_scanned, 3)
        self.assertEqual(gc_sum.high_confidence_count, 1)
        self.assertEqual(gc_sum.needs_review_count, 1)
        self.assertEqual(gc_sum.clean_count, 1)
        self.assertAlmostEqual(gc_sum.high_confidence_exposure_usd, 6400.00, places=2)
        self.assertAlmostEqual(gc_sum.needs_review_exposure_usd, 2100.00, places=2)
        self.assertEqual(gc_sum.s1_items_scored, 3)
        self.assertEqual(gc_sum.s1_input_tokens, 750)
        self.assertGreater(gc_sum.s1_cost_usd, 0.0)

        gc_findings = {f.record_id: f for f in report.findings if f.rule_id == "R-GC-CREEP"}
        self.assertEqual(set(gc_findings.keys()), {"LI-01", "LI-02"})
        self.assertEqual(gc_findings["LI-01"].bucket, BUCKET_HIGH_CONFIDENCE)
        self.assertEqual(gc_findings["LI-02"].bucket, BUCKET_NEEDS_REVIEW)
        self.assertIsNotNone(gc_findings["LI-01"].s1_receipt)
        self.assertEqual(gc_findings["LI-01"].s1_receipt["backend"], "gemini_decision_2")

        # 4. cross_table_deadline: C-201 notice 2025-06-05 vs earliest event 2025-05-01 = 35 days (>21)
        # Exposure = $25,000 - $5,000 = $20,000; C-202 (8 days) is clean!
        self.assertEqual(by_rule["R-NOTICE-21D"].rows_scanned, 2)
        self.assertEqual(by_rule["R-NOTICE-21D"].high_confidence_count, 1)
        self.assertEqual(by_rule["R-NOTICE-21D"].clean_count, 1)
        self.assertAlmostEqual(by_rule["R-NOTICE-21D"].high_confidence_exposure_usd, 20000.00, places=2)
        c201 = next(f for f in report.findings if f.rule_id == "R-NOTICE-21D")
        self.assertEqual(c201.record_id, "C-201")
        self.assertIn("35 days", c201.formula)

        # Overall exact totals
        expected_hc = 11750.50 + 5950.00 + 6400.00 + 20000.00
        expected_nr = 2100.00
        self.assertAlmostEqual(report.total_high_confidence_exposure_usd, expected_hc, places=2)
        self.assertAlmostEqual(report.total_needs_review_exposure_usd, expected_nr, places=2)
        self.assertAlmostEqual(report.total_flagged_exposure_usd, expected_hc + expected_nr, places=2)
        self.assertEqual(report.high_confidence_count, 6)
        self.assertEqual(report.needs_review_count, 1)

        # Deterministic SHA-256 receipt hash reproducibility
        report2 = run_rulebook_audit(
            rulebook_path=rb_path,
            ledger_db=self.ledger_db,
            docs_path=self.docs_json,
            s1_client=System1Client(backend=MockDecision2Backend(
                noul_probs={"LI-01": 0.94, "LI-02": 0.62, "LI-03": 0.12},
                tokens_per_item=250,
            )),
        )
        self.assertEqual(len(report.receipt_sha256), 64)
        self.assertEqual(report.receipt_sha256, report2.receipt_sha256)

    def test_s1_choice_mode_and_offline_laya_zero_cost(self) -> None:
        rb = {
            "rulebook_id": "choice_test",
            "domain": "construction",
            "title": "Choice Triage Test",
            "description": "Tests classify_batch with offline laya backend ($0 cost).",
            "contract_doc": "master_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-CHOICE",
                    "category": "gc_creep",
                    "title": "Choice Classification of Trade Items",
                    "severity": "medium",
                    "check_type": "s1_semantic_filter",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [2],
                        "clause_ref": "Section 7.4",
                        "verbatim_quote": "corporate vehicle leases, and management stipends are strictly excluded",
                    },
                    "table": "trade_line_items",
                    "id_col": "line_id",
                    "amount_col": "amount_usd",
                    "s1_mode": "choice",
                    "question": "Classify this trade line item.",
                    "choices": {
                        "gc_overhead": "General conditions or home office overhead",
                        "direct_trade": "Direct trade labor or materials",
                    },
                    "flag_choices": ["gc_overhead"],
                }
            ],
        }
        mock_laya = MockDecision2Backend(
            choice_map={
                "LI-01": {"gc_overhead": 0.91, "direct_trade": 0.09},
                "LI-02": {"gc_overhead": 0.50, "direct_trade": 0.50},
                "LI-03": {"gc_overhead": 0.04, "direct_trade": 0.96},
            },
            backend_name="laya",
        )
        report = run_rulebook_audit(
            rulebook_path=rb,
            ledger_db=self.ledger_db,
            docs_path=self.docs_json,
            s1_client=System1Client(backend=mock_laya),
        )
        self.assertEqual(report.s1_backend, "laya")
        self.assertEqual(report.s1_estimated_cost_usd, 0.0)
        self.assertEqual(report.high_confidence_count, 1)
        self.assertEqual(report.needs_review_count, 1)
        self.assertEqual(report.clean_count, 1)
        li01 = next(f for f in report.findings if f.record_id == "LI-01")
        self.assertEqual(li01.s1_receipt["choice"], "gc_overhead")

    def test_citation_verification_catches_hallucinated_pages_and_quotes(self) -> None:
        # Test against TreeMemory documents.sqlite AND generic documents.sqlite
        tm_db = self.tmp_dir / "tree_docs.sqlite"
        tm = TreeMemory(tm_db)
        tm.index_pages_json(self.docs_json, doc_id="master_agreement.pdf")
        tm.checkpoint()
        tm.close()

        corpus_tm = DocumentCorpus.load(tm_db)
        # Valid citation
        ok = corpus_tm.verify_citation(
            ContractCitation(
                doc="master_agreement.pdf",
                pages=[3],
                clause_ref="Section 11.3",
                verbatim_quote="written notice delivered within twenty-one (21) calendar days",
            )
        )
        self.assertTrue(ok.verified)
        self.assertEqual(ok.verification_status, "verified")
        self.assertIn("twenty-one (21) calendar days", ok.verified_quote)

        # Hallucinated page number (page 99 does not exist)
        bad_page = corpus_tm.verify_citation(
            ContractCitation(
                doc="master_agreement.pdf",
                pages=[99],
                clause_ref="Section 99.1",
                verbatim_quote="nonexistent clause",
            )
        )
        self.assertFalse(bad_page.verified)
        self.assertEqual(bad_page.verification_status, "page_missing")
        self.assertIn("UNVERIFIED CITATION", bad_page.warning or "")

        # Wrong page for a real quote (quote is on page 3, claimed on page 1)
        wrong_page = corpus_tm.verify_citation(
            ContractCitation(
                doc="master_agreement.pdf",
                pages=[1],
                clause_ref="Section 11.3",
                verbatim_quote="twenty-one (21) calendar days of the initial triggering site event",
            )
        )
        self.assertFalse(wrong_page.verified)
        self.assertEqual(wrong_page.verification_status, "quote_mismatch")
        self.assertIn("page(s) [3]", wrong_page.warning or "")

        # Also test generic documents.sqlite layout (e.g. from ingest.py)
        gen_db = self.tmp_dir / "documents.sqlite"
        gconn = sqlite3.connect(str(gen_db))
        gconn.executescript(
            """
            CREATE TABLE documents (doc_id TEXT, filename TEXT);
            INSERT INTO documents VALUES ('d1', 'lease_contract.pdf');
            CREATE TABLE document_pages (doc_id TEXT, page_number INTEGER, text TEXT);
            INSERT INTO document_pages VALUES ('d1', 1, 'Section 4.2(b): CAM cap is strictly enforced at $12,000.');
            """
        )
        gconn.commit()
        gconn.close()

        corpus_gen = DocumentCorpus.load(gen_db)
        gen_ok = corpus_gen.verify_citation(
            ContractCitation(
                doc="lease_contract.pdf",
                pages=[1],
                clause_ref="Section 4.2(b)",
                verbatim_quote="CAM cap is strictly enforced at $12,000",
            )
        )
        self.assertTrue(gen_ok.verified)
        self.assertEqual(gen_ok.verification_status, "verified")

        # Run full audit with a hallucinated citation and confirm report surfaces warning
        bad_rb = {
            "rulebook_id": "hallucinated_cite_test",
            "domain": "test",
            "title": "Hallucinated Citation Guard Test",
            "description": "Ensures unverified citations are flagged.",
            "contract_doc": "master_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-BAD-CITE",
                    "category": "cam_overcharge",
                    "title": "Bad Citation Rule",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [42],
                        "clause_ref": "Section 42.0",
                        "verbatim_quote": "This clause was hallucinated.",
                    },
                    "sql": "SELECT id AS record_id, 100.0 AS overcharge_usd FROM lease_charges LIMIT 1",
                }
            ],
        }
        rep = run_rulebook_audit(bad_rb, self.ledger_db, docs_path=tm_db)
        self.assertEqual(rep.unverified_citations_count, 1)
        self.assertFalse(rep.findings[0].citation.verified)
        self.assertEqual(rep.findings[0].citation.verification_status, "page_missing")

    def test_sql_assertion_blocks_mutating_sql(self) -> None:
        rb = {
            "rulebook_id": "readonly_guard",
            "domain": "security",
            "title": "Read-Only Guard",
            "description": "Mutating SQL must be rejected.",
            "rules": [
                {
                    "rule_id": "R-MUTATE",
                    "category": "bad",
                    "title": "Attempt Delete",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "sql": "DELETE FROM lease_charges",
                }
            ],
        }
        rep = run_rulebook_audit(rb, self.ledger_db)
        self.assertIsNotNone(rep.rule_summaries[0].error)
        self.assertIn("SELECT or WITH", rep.rule_summaries[0].error or "")
        # Confirm table intact
        conn = sqlite3.connect(str(self.ledger_db))
        cnt = conn.execute("SELECT COUNT(*) FROM lease_charges").fetchone()[0]
        conn.close()
        self.assertEqual(cnt, 3)

    def test_yaml_rulebook_and_minimal_yaml_fallback(self) -> None:
        yaml_text = """
# Sample YAML rulebook
rulebook_id: yaml_test_rb
domain: procurement
title: "Municipal Procurement Audit"
description: Checks cap overruns
contract_doc: master_agreement.pdf
rules:
  - rule_id: R-YAML-1
    category: cam_overcharge
    title: Over-Cap Charges
    severity: high
    check_type: sql_assertion
    contract_citation:
      doc: master_agreement.pdf
      pages: [1]
      clause_ref: "Section 4.2(b)"
      verbatim_quote: "annual CAM cap stated in Exhibit B"
    source_table: lease_charges
    sql: |
      SELECT id AS record_id,
             ROUND(billed_usd - cap_usd, 2) AS overcharge_usd
      FROM lease_charges
      WHERE billed_usd > cap_usd
"""
        yaml_path = self.tmp_dir / "audit_rules.yaml"
        yaml_path.write_text(yaml_text, encoding="utf-8")

        # 1. Standard load_rulebook (PyYAML if installed)
        rb = load_rulebook(yaml_path)
        self.assertEqual(rb.rulebook_id, "yaml_test_rb")
        self.assertEqual(len(rb.rules), 1)
        self.assertEqual(rb.rules[0].contract_citation.pages, [1])

        # 2. Direct test of zero-dependency stdlib fallback YAML parser
        fallback_parsed = _minimal_yaml_load(yaml_text)
        rb_fallback = load_rulebook(fallback_parsed)
        self.assertEqual(rb_fallback.rulebook_id, "yaml_test_rb")
        self.assertEqual(rb_fallback.rules[0].rule_id, "R-YAML-1")
        self.assertEqual(rb_fallback.rules[0].contract_citation.pages, [1])
        self.assertIn("SELECT id AS record_id", rb_fallback.rules[0].params["sql"])

    def test_render_proof_packet_html_csv_json_and_xss_safety(self) -> None:
        rb_path = self.tmp_dir / "rulebook.json"
        rb_path.write_text(json.dumps(self._build_full_rulebook_dict(), indent=2), encoding="utf-8")

        mock_backend = MockDecision2Backend(
            noul_probs={
                "LI-01": 0.94,
                "LI-02": 0.62,
                "LI-03": 0.45,  # Trigger NEEDS_REVIEW for the XSS-payload row to test HTML escaping!
            },
            tokens_per_item=200,
        )
        report = run_rulebook_audit(
            rulebook_path=rb_path,
            ledger_db=self.ledger_db,
            docs_path=self.docs_json,
            s1_client=System1Client(backend=mock_backend),
        )

        out_dir = self.tmp_dir / "proof_out"
        paths = render_proof_packet(report, out_dir)
        self.assertEqual(set(paths.keys()), {"html", "csv", "json"})

        html_path = Path(paths["html"])
        csv_path = Path(paths["csv"])
        json_path = Path(paths["json"])
        self.assertTrue(html_path.exists())
        self.assertTrue(csv_path.exists())
        self.assertTrue(json_path.exists())

        # 1. Verify JSON artifact
        rep_json = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertEqual(rep_json["receipt_sha256"], report.receipt_sha256)
        self.assertEqual(len(rep_json["findings"]), len(report.findings))
        self.assertAlmostEqual(
            rep_json["total_high_confidence_exposure_usd"],
            report.total_high_confidence_exposure_usd,
            places=2,
        )

        # 2. Verify CSV artifact totals & columns
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows), len(report.findings))
        csv_total = round(sum(float(r["exposure_usd"]) for r in rows), 2)
        self.assertAlmostEqual(csv_total, report.total_flagged_exposure_usd, places=2)
        self.assertTrue(all(r["citation_verified"] == "true" for r in rows))

        # 3. Verify self-contained offline HTML
        html_text = html_path.read_text(encoding="utf-8")
        # Zero external CDN references
        self.assertNotIn("https://", html_text)
        self.assertNotIn("http://", html_text)
        # Header metrics & SHA-256 receipt
        self.assertIn("Q2 Commercial &amp; Trade Audit", html_text)
        self.assertIn(f"${report.total_high_confidence_exposure_usd:,.2f}", html_text)
        self.assertIn(report.receipt_sha256[:12], html_text)
        # 3-part inline Proof Drawer sections + operator controls
        self.assertIn("1. Exact Math / Deterministic Formula", html_text)
        self.assertIn("2. Verbatim Document Proof", html_text)
        self.assertIn("3. Raw Source Record &amp; Decision-2 Receipt", html_text)
        self.assertIn("Stage / Approve", html_text)
        self.assertIn("Dismiss", html_text)
        self.assertIn("Export Reviewed CSV", html_text)
        self.assertIn("localStorage", html_text)

        # Embedded JSON script block must parse cleanly even when ledger contains `</script>`
        m = re.search(
            r'<script type="application/json" id="audit-data">(.*?)</script>',
            html_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(m)
        embedded = json.loads(m.group(1))
        self.assertEqual(embedded["receipt_sha256"], report.receipt_sha256)
        self.assertEqual(len(embedded["findings"]), len(report.findings))
        li03_embedded = next(f for f in embedded["findings"] if f["record_id"] == "LI-03")
        self.assertIn("</script>", li03_embedded["raw_record"]["description"])

    def test_ingest_schema_compatibility_entity_clusters_and_multidoc_json(self) -> None:
        """Verify seamless integration with `ingest.py` `_entity_clusters` (`raw_variant`) and `documents_pages.json`."""
        db = self.tmp_dir / "ingest_compat.sqlite"
        conn = sqlite3.connect(str(db))
        conn.executescript(
            """
            CREATE TABLE _entity_clusters (
                cluster_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                normalized_key TEXT NOT NULL,
                raw_variant TEXT NOT NULL,
                occurrence_count INTEGER NOT NULL,
                variant_count INTEGER NOT NULL,
                similarity REAL NOT NULL,
                source_tables TEXT NOT NULL,
                source_columns TEXT NOT NULL
            );
            INSERT INTO _entity_clusters VALUES
                ('CL-001', 'Alpha Mechanical', 'ALPHA MECHANIC', 'Alpha Mech Svcs', 1, 2, 0.92, '["ap"]', '["vendor"]'),
                ('CL-001', 'Alpha Mechanical', 'ALPHA MECHANIC', 'ALPHA MECHANICAL CONTRACTORS LLC', 1, 2, 1.0, '["ap"]', '["vendor"]');

            CREATE TABLE ap (
                id TEXT PRIMARY KEY,
                vendor TEXT,
                invoice_number TEXT,
                invoice_date TEXT,
                amount REAL,
                description TEXT,
                _source_file TEXT,
                _source_row INTEGER
            );
            INSERT INTO ap VALUES
                ('V-1', 'Alpha Mech Svcs', 'INV-77', '2025-07-01', 3100.00, 'Boiler valve overhaul', 'ap.xlsx', 4),
                ('V-2', 'ALPHA MECHANICAL CONTRACTORS LLC', 'INV-77', '2025-07-04', 3100.00, 'Boiler valve overhaul', 'ap.xlsx', 9);
            """
        )
        conn.commit()
        conn.close()

        multi_json = self.tmp_dir / "ingest_documents_pages.json"
        multi_json.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "documents": [
                        {
                            "doc_id": "doc_a",
                            "title": "Service Agreement",
                            "source_file": "contracts/service_agreement.pdf",
                            "pages": [
                                {"page_number": 1, "text": "Clause 9.2: Duplicate invoices are strictly prohibited."}
                            ],
                        }
                    ],
                    "pages": [
                        {
                            "doc_id": "doc_a",
                            "source_file": "contracts/service_agreement.pdf",
                            "page_number": 1,
                            "text": "Clause 9.2: Duplicate invoices are strictly prohibited.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        rb = {
            "rulebook_id": "ingest_compat_rb",
            "domain": "ap_audit",
            "title": "Ingest Compat Audit",
            "description": "Tests ingest.py schema interop.",
            "contract_doc": "service_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-DUP",
                    "category": "duplicate_billing",
                    "title": "Clustered Duplicate Invoices",
                    "severity": "high",
                    "check_type": "duplicate_detector",
                    "contract_citation": {
                        "doc": "service_agreement.pdf",
                        "pages": [1],
                        "clause_ref": "Clause 9.2",
                        "verbatim_quote": "Duplicate invoices are strictly prohibited",
                    },
                    "table": "ap",
                    "id_col": "id",
                    "vendor_col": "vendor",
                    "amount_col": "amount",
                    "date_col": "invoice_date",
                    "invoice_col": "invoice_number",
                    "description_col": "description",
                }
            ],
        }
        report = run_rulebook_audit(rb, db, docs_path=multi_json)
        self.assertEqual(report.unverified_citations_count, 0)
        self.assertEqual(report.high_confidence_count, 1)
        self.assertEqual(report.findings[0].record_id, "V-2")
        self.assertIn("_entity_clusters", report.findings[0].formula)
        self.assertTrue(report.findings[0].citation.verified)


if __name__ == "__main__":
    unittest.main()
