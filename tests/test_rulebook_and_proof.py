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

from unittest import mock

from harness.proof_packet import render_proof_packet
import harness.rulebook as rulebook_mod
from harness.rulebook import (
    BUCKET_HIGH_CONFIDENCE,
    BUCKET_NEEDS_REVIEW,
    ContractCitation,
    DocumentCorpus,
    _quote_matches_text,
    load_rulebook,
    parse_rulebook_text,
    run_rulebook_audit,
    validate_rulebook,
)
from harness.system1 import (
    GeminiDecision2Backend,
    LayaBackend,
    System1Backend,
    System1Client,
)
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

    def test_yaml_rulebook_and_pyyaml_requirement(self) -> None:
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

        # D3: _minimal_yaml_load is removed
        self.assertFalse(hasattr(rulebook_mod, "_minimal_yaml_load"))

        # 1. Standard load_rulebook when PyYAML is available
        if rulebook_mod._pyyaml is not None:
            rb = load_rulebook(yaml_path)
            self.assertEqual(rb.rulebook_id, "yaml_test_rb")
            self.assertEqual(len(rb.rules), 1)
            self.assertEqual(rb.rules[0].contract_citation.pages, [1])
            self.assertIn("SELECT id AS record_id", rb.rules[0].params["sql"])

        # 2. Clear error when PyYAML is missing (JSON still works with zero deps)
        with mock.patch.object(rulebook_mod, "_pyyaml", None):
            with self.assertRaises(RuntimeError) as ctx:
                parse_rulebook_text(yaml_text, suffix=".yaml")
            self.assertIn("PyYAML", str(ctx.exception))
            json_ok = parse_rulebook_text('{"rulebook_id":"j1","rules":[]}', suffix=".json")
            self.assertEqual(json_ok["rulebook_id"], "j1")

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
        self.assertEqual(report.verified_citations_count, 1)
        self.assertEqual(report.failed_rules_count, 0)
        self.assertEqual(report.high_confidence_count, 1)
        self.assertEqual(report.findings[0].record_id, "V-2")
        self.assertIn("_entity_clusters", report.findings[0].formula)
        self.assertTrue(report.findings[0].citation.verified)

    # ------------------------------------------------------------------
    # Security & Functional Regression Tests (P0 / P1 Hardening)
    # ------------------------------------------------------------------

    def test_s_h7_sqlite_recursive_cte_deadline_limit_length_and_max_rows(self) -> None:
        # 1. Infinite recursive CTE stopped by per-rule query_timeout_s deadline
        cte_rb = {
            "rulebook_id": "cte_dos_guard",
            "rules": [
                {
                    "rule_id": "R-INF-CTE",
                    "check_type": "sql_assertion",
                    "query_timeout_s": 0.15,
                    "sql": (
                        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM cnt) "
                        "SELECT x AS record_id, 1.0 AS overcharge_usd FROM cnt WHERE x > 100000000"
                    ),
                }
            ],
        }
        rep_cte = run_rulebook_audit(cte_rb, self.ledger_db, query_timeout_s=0.15)
        self.assertEqual(rep_cte.failed_rules_count, 1)
        self.assertIsNotNone(rep_cte.rule_summaries[0].error)
        self.assertIn("interrupt", (rep_cte.rule_summaries[0].error or "").lower())

        # 2. SQLITE_LIMIT_LENGTH blocks huge zeroblob allocation (>10 MB) on Python >= 3.11
        if hasattr(sqlite3.Connection, "setlimit"):
            blob_rb = {
                "rulebook_id": "blob_dos_guard",
                "rules": [
                    {
                        "rule_id": "R-BLOB",
                        "check_type": "sql_assertion",
                        "sql": "SELECT 1 AS record_id, zeroblob(20000000) AS big_blob",
                    }
                ],
            }
            rep_blob = run_rulebook_audit(blob_rb, self.ledger_db)
            self.assertEqual(rep_blob.failed_rules_count, 1)
            self.assertIn("too big", (rep_blob.rule_summaries[0].error or "").lower())

        # 3. max_rows enforces bounded fetchmany(max_rows + 1)
        rows_rb = {
            "rulebook_id": "max_rows_guard",
            "rules": [
                {
                    "rule_id": "R-MAX-ROWS",
                    "check_type": "sql_assertion",
                    "max_rows": 2,
                    "sql": "SELECT id AS record_id, billed_usd AS overcharge_usd FROM lease_charges",
                }
            ],
        }
        rep_max = run_rulebook_audit(rows_rb, self.ledger_db)
        self.assertEqual(rep_max.failed_rules_count, 1)
        self.assertIn("max_rows", (rep_max.rule_summaries[0].error or ""))

        # Truncate mode succeeds cleanly when explicitly opted in
        rows_rb["rules"][0]["truncate_on_max_rows"] = True
        rep_trunc = run_rulebook_audit(rows_rb, self.ledger_db)
        self.assertEqual(rep_trunc.failed_rules_count, 0)
        self.assertEqual(len(rep_trunc.findings), 2)

    def test_s_m3_single_pass_sql_tokenizer_and_where_sql_union_authorizer(self) -> None:
        # 1. `WITH a AS (SELECT '--') DELETE FROM lease_charges` MUST be blocked by single-pass tokenizer
        rb_del = {
            "rulebook_id": "cte_delete_guard",
            "rules": [
                {
                    "rule_id": "R-CTE-DEL",
                    "check_type": "sql_assertion",
                    "sql": "WITH a AS (SELECT '--') DELETE FROM lease_charges",
                }
            ],
        }
        rep = run_rulebook_audit(rb_del, self.ledger_db)
        self.assertEqual(rep.failed_rules_count, 1)
        self.assertIn("Forbidden mutating SQL", rep.rule_summaries[0].error or "")

        # 2. Cross-table UNION SELECT inside where_sql MUST be blocked by set_readonly_authorizer(allowed_tables={table})
        rb_union = {
            "rulebook_id": "where_union_guard",
            "rules": [
                {
                    "rule_id": "R-UNION-EXFIL",
                    "check_type": "duplicate_detector",
                    "table": "ap_invoices",
                    "id_col": "invoice_id",
                    "vendor_col": "vendor",
                    "amount_col": "amount_usd",
                    "where_sql": (
                        "1=0) UNION SELECT 1, id, tenant, charge_type, '2025-03-01', billed_usd, "
                        "charge_type, _source_file, _source_row FROM lease_charges WHERE (1=1"
                    ),
                }
            ],
        }
        rep_u = run_rulebook_audit(rb_union, self.ledger_db)
        self.assertEqual(rep_u.failed_rules_count, 1)
        err_u = (rep_u.rule_summaries[0].error or "").lower()
        self.assertTrue("prohibited" in err_u or "not authorized" in err_u, f"Unexpected error: {err_u}")

        # 3. Structured `filters: [{col, op, value}]` works cleanly with bound params
        rb_filt = {
            "rulebook_id": "structured_filters_test",
            "rules": [
                {
                    "rule_id": "R-FILT",
                    "check_type": "duplicate_detector",
                    "table": "ap_invoices",
                    "id_col": "invoice_id",
                    "vendor_col": "vendor",
                    "amount_col": "amount_usd",
                    "date_col": "invoice_date",
                    "invoice_col": "invoice_number",
                    "description_col": "description",
                    "filters": [{"col": "amount_usd", "op": ">=", "value": 4000.0}],
                }
            ],
        }
        rep_f = run_rulebook_audit(rb_filt, self.ledger_db)
        self.assertEqual(rep_f.failed_rules_count, 0)
        self.assertEqual([f.record_id for f in rep_f.findings], ["AP-101"])

    def test_s_m4_sqlite_filename_query_injection_stays_readonly(self) -> None:
        tricky_db = self.tmp_dir / "a.db?mode=rw&z="
        conn = sqlite3.connect(str(tricky_db))
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val REAL)")
        conn.execute("INSERT INTO t VALUES (1, 100.0)")
        conn.commit()
        conn.close()

        # Verify read-only open works on tricky filename AND rejects writes
        ro_conn = rulebook_mod.open_readonly_sqlite(tricky_db)
        try:
            self.assertEqual(ro_conn.execute("SELECT COUNT(*) FROM t").fetchone()[0], 1)
            with self.assertRaises(sqlite3.DatabaseError):
                ro_conn.execute("DELETE FROM t")
        finally:
            ro_conn.close()

        rb = {
            "rulebook_id": "tricky_filename_test",
            "rules": [
                {
                    "rule_id": "R-TRICKY",
                    "check_type": "sql_assertion",
                    "source_table": "t",
                    "sql": "SELECT id AS record_id, val AS overcharge_usd FROM t",
                }
            ],
        }
        rep = run_rulebook_audit(rb, tricky_db)
        self.assertEqual(rep.failed_rules_count, 0)
        self.assertEqual(len(rep.findings), 1)

    def test_a2_citation_word_boundaries_min_length_and_page_only(self) -> None:
        # Word boundaries: "1.3" must NOT match "11.3" or "$1.35"
        self.assertFalse(_quote_matches_text("1.3", "Section 11.3 Twenty-One Day Notice Bar"))
        self.assertFalse(_quote_matches_text("1.3", "The surcharge is $1.35 per square foot."))
        self.assertFalse(_quote_matches_text("1.3", "Budget capped at $1.3 million."))
        self.assertTrue(_quote_matches_text("1.3", "Section 1.3 Allowance reconciliation rules."))
        self.assertTrue(_quote_matches_text("1.3", "Pursuant to §1.3, unused allowances revert."))

        corpus = DocumentCorpus.load(self.docs_json)

        # Short quote (< 12 chars) rejected as `quote_too_short` unless allow_short_quote=True
        short_cit = ContractCitation(
            doc="master_agreement.pdf",
            pages=[1],
            verbatim_quote="Article 4",
        )
        res_short = corpus.verify_citation(short_cit)
        self.assertFalse(res_short.verified)
        self.assertEqual(res_short.verification_status, "quote_too_short")

        short_allowed = corpus.verify_citation(
            ContractCitation(
                doc="master_agreement.pdf",
                pages=[1],
                verbatim_quote="Article 4",
                allow_short_quote=True,
            )
        )
        self.assertTrue(short_allowed.verified)
        self.assertEqual(short_allowed.verification_status, "verified")

        # Pages-only fallback returns status="page_only" and verified=False (not counted as verified)
        page_only = corpus.verify_citation(
            ContractCitation(doc="master_agreement.pdf", pages=[1])
        )
        self.assertFalse(page_only.verified)
        self.assertEqual(page_only.verification_status, "page_only")

        rb_po = {
            "rulebook_id": "page_only_test",
            "contract_doc": "master_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-PO",
                    "check_type": "sql_assertion",
                    "contract_citation": {"doc": "master_agreement.pdf", "pages": [1]},
                    "sql": "SELECT id AS record_id, billed_usd AS overcharge_usd FROM lease_charges LIMIT 1",
                }
            ],
        }
        rep_po = run_rulebook_audit(rb_po, self.ledger_db, docs_path=self.docs_json)
        self.assertEqual(rep_po.verified_citations_count, 0)
        self.assertEqual(rep_po.unverified_citations_count, 1)
        self.assertEqual(rep_po.rule_summaries[0].citation_status, "page_only")

    def test_a3_s1_budget_cap_max_items_dry_run_and_sqlite_cache(self) -> None:
        rb = {
            "rulebook_id": "a3_controls",
            "contract_doc": "master_agreement.pdf",
            "rules": [
                {
                    "rule_id": "R-S1-BUDGET",
                    "check_type": "s1_semantic_filter",
                    "contract_citation": {
                        "doc": "master_agreement.pdf",
                        "pages": [2],
                        "verbatim_quote": "Home office overhead, corporate vehicle leases, and management stipends are strictly excluded",
                    },
                    "table": "trade_line_items",
                    "id_col": "line_id",
                    "amount_col": "amount_usd",
                    "s1_mode": "noul",
                    "statement": "Is this home office overhead?",
                }
            ],
        }

        # 1. dry_run=True makes ZERO S1 calls
        mock_b = MockDecision2Backend(noul_probs={"LI-01": 0.95})
        rep_dry = run_rulebook_audit(
            rb, self.ledger_db, docs_path=self.docs_json, s1_client=System1Client(backend=mock_b), dry_run=True
        )
        self.assertEqual(rep_dry.failed_rules_count, 0)
        self.assertEqual(len(mock_b.seen_states), 0)
        self.assertEqual(rep_dry.s1_calls, 0)

        # 2. per-rule max_items blocks runaway batch
        rb_cap = json.loads(json.dumps(rb))
        rb_cap["rules"][0]["max_items"] = 2
        rep_cap = run_rulebook_audit(
            rb_cap, self.ledger_db, docs_path=self.docs_json, s1_client=System1Client(backend=mock_b)
        )
        self.assertEqual(rep_cap.failed_rules_count, 1)
        self.assertIn("max_items", rep_cap.rule_summaries[0].error or "")
        self.assertEqual(len(mock_b.seen_states), 0)

        # 3. global max_cost_usd stops paid calls before spend
        rep_budget = run_rulebook_audit(
            rb,
            self.ledger_db,
            docs_path=self.docs_json,
            s1_client=System1Client(backend=MockDecision2Backend(noul_probs={"LI-01": 0.95})),
            max_cost_usd=0.000001,
        )
        self.assertEqual(rep_budget.failed_rules_count, 1)
        self.assertIn("budget exceeded", (rep_budget.rule_summaries[0].error or "").lower())

        # 4. SQLite S1 cache prevents duplicate calls across runs
        cache_db = self.tmp_dir / "s1_cache.sqlite"
        b1 = MockDecision2Backend(noul_probs={"LI-01": 0.94, "LI-02": 0.10, "LI-03": 0.05})
        r1 = run_rulebook_audit(
            rb, self.ledger_db, docs_path=self.docs_json, s1_client=System1Client(backend=b1), s1_cache_db=cache_db
        )
        self.assertEqual(len(b1.seen_states), 3)
        self.assertEqual(r1.high_confidence_count, 1)

        b2 = MockDecision2Backend(noul_probs={"LI-01": 0.94, "LI-02": 0.10, "LI-03": 0.05})
        r2 = run_rulebook_audit(
            rb, self.ledger_db, docs_path=self.docs_json, s1_client=System1Client(backend=b2), s1_cache_db=cache_db
        )
        self.assertEqual(len(b2.seen_states), 0)  # 100% cache hit!
        self.assertEqual(r2.high_confidence_count, 1)

    def test_b_h5_view_without_rowid_null_confidence_and_missing_flag_choices(self) -> None:
        conn = sqlite3.connect(str(self.ledger_db))
        conn.executescript(
            """
            CREATE VIEW v_ap AS SELECT invoice_id, vendor, invoice_number, invoice_date, amount_usd, description FROM ap_invoices;
            CREATE TABLE no_rowid_items (
                line_id TEXT PRIMARY KEY,
                description TEXT,
                amount_usd REAL
            ) WITHOUT ROWID;
            INSERT INTO no_rowid_items VALUES ('NR-1', 'Home office lease', 500.0);
            """
        )
        conn.commit()
        conn.close()

        # VIEW in duplicate_detector, WITHOUT ROWID in s1_semantic_filter, NULL confidence in sql_assertion
        rb = {
            "rulebook_id": "bh5_edge_cases",
            "rules": [
                {
                    "rule_id": "R-VIEW-DUP",
                    "check_type": "duplicate_detector",
                    "table": "v_ap",
                    "id_col": "invoice_id",
                    "vendor_col": "vendor",
                    "amount_col": "amount_usd",
                    "date_col": "invoice_date",
                    "invoice_col": "invoice_number",
                    "description_col": "description",
                },
                {
                    "rule_id": "R-NO-ROWID",
                    "check_type": "s1_semantic_filter",
                    "table": "no_rowid_items",
                    "id_col": "line_id",
                    "amount_col": "amount_usd",
                    "s1_mode": "noul",
                    "statement": "Is this home office overhead?",
                },
                {
                    "rule_id": "R-NULL-CONF",
                    "check_type": "sql_assertion",
                    "sql": "SELECT id AS record_id, 100.0 AS overcharge_usd, NULL AS confidence FROM lease_charges LIMIT 1",
                },
                {
                    "rule_id": "R-CHOICE-NO-FLAGS",
                    "check_type": "s1_semantic_filter",
                    "table": "no_rowid_items",
                    "s1_mode": "choice",
                    "choices": ["overhead", "trade"],
                    "question": "Classify?",
                },
            ],
        }
        mock_b = MockDecision2Backend(noul_probs={"NR-1": 0.95})
        rep = run_rulebook_audit(rb, self.ledger_db, s1_client=System1Client(backend=mock_b))
        by_id = {rs.rule_id: rs for rs in rep.rule_summaries}
        self.assertIsNone(by_id["R-VIEW-DUP"].error)
        self.assertIsNone(by_id["R-NO-ROWID"].error)
        self.assertIsNone(by_id["R-NULL-CONF"].error)
        self.assertIsNotNone(by_id["R-CHOICE-NO-FLAGS"].error)
        self.assertIn("flag_choices", by_id["R-CHOICE-NO-FLAGS"].error or "")
        self.assertEqual(rep.failed_rules_count, 1)

        null_conf_f = next(f for f in rep.findings if f.rule_id == "R-NULL-CONF")
        self.assertEqual(null_conf_f.confidence, 1.0)

    def test_b_m3_record_id_zero_deadline_formula_and_credit_memos(self) -> None:
        conn = sqlite3.connect(str(self.ledger_db))
        conn.executescript(
            """
            CREATE TABLE zero_id_tbl (id INTEGER PRIMARY KEY, amount REAL);
            INSERT INTO zero_id_tbl VALUES (0, 250.0);

            CREATE TABLE credit_ap (
                id TEXT PRIMARY KEY,
                vendor TEXT,
                invoice_number TEXT,
                invoice_date TEXT,
                amount_usd REAL,
                description TEXT
            );
            INSERT INTO credit_ap VALUES
                ('CR-1', 'Credit Co', 'CM-10', '2025-03-01', -500.00, 'Credit memo'),
                ('CR-2', 'Credit Co', 'CM-10', '2025-03-02', -500.00, 'Credit memo'),
                ('ND-1', 'NullDate Co', 'ND-10', NULL, 900.00, 'Same invoice no date'),
                ('ND-2', 'NullDate Co', 'ND-10', '2025-03-01', 900.00, 'Same invoice no date');

            CREATE TABLE left_ev (id TEXT, ref TEXT, ev_date TEXT, amt REAL);
            CREATE TABLE right_ev (id TEXT, ref TEXT, notice_date TEXT);
            INSERT INTO left_ev VALUES
                ('L-1', 'REF-1', '2025-01-01', 1000.0),
                ('L-2', 'REF-2', '2025-01-01', 500.0);
            INSERT INTO right_ev VALUES
                ('R-1A', 'REF-1', '2025-01-10'),
                ('R-1B', 'REF-1', '2025-01-15'),
                ('R-2A', 'REF-2', '2025-01-03');
            """
        )
        conn.commit()
        conn.close()

        rb = {
            "rulebook_id": "bm3_regressions",
            "rules": [
                {
                    "rule_id": "R-ZERO-ID",
                    "check_type": "sql_assertion",
                    "sql": "SELECT id AS record_id, amount AS overcharge_usd FROM zero_id_tbl",
                },
                {
                    "rule_id": "R-CREDITS-AND-NULL-DATE",
                    "check_type": "duplicate_detector",
                    "table": "credit_ap",
                    "id_col": "id",
                    "vendor_col": "vendor",
                    "amount_col": "amount_usd",
                    "date_col": "invoice_date",
                    "invoice_col": "invoice_number",
                    "description_col": "description",
                    "date_window_days": 30,
                },
                {
                    "rule_id": "R-BAD-DATE-COL",
                    "check_type": "duplicate_detector",
                    "table": "credit_ap",
                    "amount_col": "amount_usd",
                    "date_col": "nonexistent_col",
                },
                {
                    "rule_id": "R-RIGHT-AFTER-LEFT",
                    "check_type": "cross_table_deadline",
                    "left_table": "left_ev",
                    "right_table": "right_ev",
                    "left_join_col": "ref",
                    "right_join_col": "ref",
                    "left_date_col": "ev_date",
                    "right_date_col": "notice_date",
                    "id_col": "id",
                    "exposure_col": "amt",
                    "max_days": 5,
                    "direction": "right_after_left",
                    "aggregate_right": "all",
                },
            ],
        }
        rep = run_rulebook_audit(rb, self.ledger_db)
        by_id = {rs.rule_id: rs for rs in rep.rule_summaries}

        # 1. record_id = 0 preserved as "0"
        f_zero = next(f for f in rep.findings if f.rule_id == "R-ZERO-ID")
        self.assertEqual(f_zero.record_id, "0")

        # 2. Negative credit memos NOT reported as positive overcharges, AND NULL date does NOT bypass date_window
        self.assertIsNone(by_id["R-CREDITS-AND-NULL-DATE"].error)
        self.assertEqual(by_id["R-CREDITS-AND-NULL-DATE"].high_confidence_count, 0)
        self.assertEqual(by_id["R-CREDITS-AND-NULL-DATE"].needs_review_count, 0)

        # 3. Explicit nonexistent date_col raises validation error
        self.assertIsNotNone(by_id["R-BAD-DATE-COL"].error)
        self.assertIn("nonexistent_col", by_id["R-BAD-DATE-COL"].error or "")

        # 4. right_after_left formula prints `right - left = +lag` and clean_count counts unique left rows (L-2 is clean = 1)
        ral_findings = [f for f in rep.findings if f.rule_id == "R-RIGHT-AFTER-LEFT"]
        self.assertEqual(len(ral_findings), 2)
        self.assertEqual(by_id["R-RIGHT-AFTER-LEFT"].clean_count, 1)
        for f in ral_findings:
            self.assertTrue(
                f.formula.startswith("right_ev.notice_date ("),
                f"Expected right_ev - left_ev formula, got: {f.formula}",
            )

    def test_a4_validate_rulebook_and_s_l3_receipt_integrity(self) -> None:
        valid_rb = self._build_full_rulebook_dict()
        self.assertEqual(validate_rulebook(valid_rb, ledger_db=self.ledger_db), [])

        invalid_rb = {
            "schema_version": "9.9",
            "rulebook_id": "bad_rb",
            "bogus_top": 123,
            "rules": [
                {
                    "rule_id": "R1",
                    "check_type": "duplicate_detector",
                    "table": "ap_invoices",
                    "date_col": "no_such_col",
                    "bogus_param": True,
                },
                {
                    "rule_id": "R2",
                    "check_type": "unknown_check",
                },
            ],
        }
        errs = validate_rulebook(invalid_rb, ledger_db=self.ledger_db)
        joined = "\n".join(errs)
        self.assertIn("bogus_top", joined)
        self.assertIn("schema_version", joined)
        self.assertIn("bogus_param", joined)
        self.assertIn("no_such_col", joined)
        self.assertIn("unknown_check", joined)

        # S-L3: Receipt hash MUST change when rule SQL/params OR ledger bytes change
        rb1 = {
            "rulebook_id": "hash_test",
            "rules": [
                {
                    "rule_id": "R-H",
                    "check_type": "sql_assertion",
                    "sql": "SELECT id AS record_id, 0.0 AS overcharge_usd FROM lease_charges WHERE billed_usd > 999999",
                }
            ],
        }
        rb2 = {
            "rulebook_id": "hash_test",
            "rules": [
                {
                    "rule_id": "R-H",
                    "check_type": "sql_assertion",
                    "sql": "SELECT id AS record_id, 0.0 AS overcharge_usd FROM lease_charges WHERE billed_usd > 888888",
                }
            ],
        }
        rep1 = run_rulebook_audit(rb1, self.ledger_db)
        rep2 = run_rulebook_audit(rb2, self.ledger_db)
        self.assertNotEqual(rep1.receipt_sha256, rep2.receipt_sha256)

        # Mutate ledger DB and verify receipt changes even when findings are identical
        conn = sqlite3.connect(str(self.ledger_db))
        conn.execute("UPDATE lease_charges SET tenant = 'Acme Retail Updated' WHERE id = 'CHG-002'")
        conn.commit()
        conn.close()
        rep1_after = run_rulebook_audit(rb1, self.ledger_db)
        self.assertNotEqual(rep1.receipt_sha256, rep1_after.receipt_sha256)

    def test_s_h3_s_m1_b_m2_system1_host_binding_fail_closed_and_batch_stats(self) -> None:
        # S-H3: GEMINI_API_KEY refused for non-Google host and cleartext HTTP
        with self.assertRaises(ValueError):
            GeminiDecision2Backend(api_key="secret", base_url="https://evil.example.com/v1beta/decisions")
        with self.assertRaises(ValueError):
            GeminiDecision2Backend(api_key="secret", base_url="http://127.0.0.1:8797")
        with self.assertRaises(ValueError):
            GeminiDecision2Backend(api_key="secret", base_url="http://generativelanguage.googleapis.com/v1beta/decisions")

        # S-H3: Laya refuses cleartext non-loopback HTTP
        with self.assertRaises(ValueError):
            LayaBackend(base_url="http://evil.example.com:8797", api_key="secret")
        # Loopback HTTP and HTTPS are allowed for Laya
        self.assertEqual(LayaBackend(base_url="http://127.0.0.1:8797").base_url, "http://127.0.0.1:8797")

        # S-M1: Missing is_dangerous / missing answers / None confidence fail CLOSED by default
        class MalformedBackend(System1Backend):
            name = "malformed"

            def __init__(self, payload: dict[str, Any]) -> None:
                self._payload = payload
                self.last_state = ""

            def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
                self.last_state = state
                return self._payload

        for bad_payload in (
            {},
            {"answers": {}},
            {"answers": {"is_dangerous": {}}},
            {"answers": {"is_dangerous": {"noul": None}}},
            {"answers": {"is_dangerous": {"noul": 0.05, "confidence": None}}},
            {"answers": {"is_dangerous": {"noul": "not-a-number"}}},
        ):
            mb = MalformedBackend(bad_payload)
            client_closed = System1Client(backend=mb, fail_open_on_error=False)
            verdict = client_closed.check_command_safety("ls -la")
            self.assertFalse(verdict.allowed, f"Must fail closed on {bad_payload}")
            self.assertEqual(verdict.risk_prob, 1.0)
            self.assertIn("<command>", mb.last_state)
            self.assertIn("</command>", mb.last_state)

            client_open = System1Client(backend=mb, fail_open_on_error=True)
            v_open = client_open.check_command_safety("ls -la")
            self.assertTrue(v_open.allowed)

        # B-M2: float(None) in noul_batch and classify_batch must NOT crash
        mb_null = MalformedBackend(
            {
                "answers": {
                    "noul_q": {"noul": None, "confidence": None},
                    "label": {"choice": "a", "probabilities": {"a": None, "b": 0.5}, "confidence": None, "answer_confidence": None},
                }
            }
        )
        c_null = System1Client(backend=mb_null)
        n_res = c_null.noul_batch(["item1"], "statement")
        self.assertEqual(n_res[0].probability, 0.0)
        c_res = c_null.classify_batch(["item1"], ["a", "b"], "question")
        self.assertEqual(c_res[0].choice, "a")

        # B-M2: query_batch stats accurately count actual batch calls
        laya_calls = {"n": 0}

        def mock_laya_transport(url, payload, method, headers, timeout_s):
            laya_calls["n"] += 1
            return {
                "results": [
                    {"answers": {"noul_q": {"noul": 0.5, "confidence": 0.5}}, "usage": {"input_tokens": 10}}
                    for _ in payload["states"]
                ]
            }

        laya_client = System1Client(backend=LayaBackend(transport=mock_laya_transport))
        laya_client.noul_batch(["a", "b", "c", "d", "e"], "stmt", batch_size=2)
        self.assertEqual(laya_calls["n"], 3)
        self.assertEqual(laya_client.stats.batch_calls, 3)
        self.assertEqual(laya_client.stats.calls, 3)


if __name__ == "__main__":
    unittest.main()
