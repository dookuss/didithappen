"""Offline unit tests for DidItHappen Autonomous Rulebook Creator (`rulebook_creator.py`)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from harness.mcp_server import LocalHarnessMCPServer
from harness.rulebook import DocumentCorpus, run_rulebook_audit, validate_rulebook
from harness.rulebook_creator import (
    create_rulebook_draft,
    profile_ledger_sqlite,
    screen_contract_pages,
)


class _MockLLM:
    """Deterministic stub matching GeminiGenerateClient's generate_json interface."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.prompts: list[str] = []

    def generate_json(self, prompt: str, **kwargs: Any) -> Any:
        self.prompts.append(prompt)
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        self.input_tokens += 500
        self.output_tokens += 200
        self.cost_usd += 0.001
        return self._responses[idx]


class TestRulebookCreator(unittest.TestCase):
    def _build_fixture(self, tmp: Path) -> tuple[Path, Path]:
        docs_json = tmp / "documents_pages.json"
        pages = [
            {
                "doc_id": "sample_msa.pdf",
                "page_number": 1,
                "text": (
                    "SECTION 3.2 RATE CAP.\n"
                    "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.\n"
                ),
            },
            {
                "doc_id": "sample_msa.pdf",
                "page_number": 2,
                "text": (
                    "SECTION 5.1 NOTICE DEADLINE.\n"
                    "Written claim notice must be submitted within 15 calendar days of the triggering event.\n"
                    "SECTION 7.4 PHYSICAL SITE SAFETY.\n"
                    "Contractor shall maintain hard hats and safety signage at all work zones.\n"
                ),
            },
        ]
        docs_json.write_text(
            json.dumps({"documents": [{"doc_id": "sample_msa.pdf", "pages": pages}]}),
            encoding="utf-8",
        )

        ledger_db = tmp / "ingested_ledger.sqlite"
        conn = sqlite3.connect(ledger_db)
        conn.execute(
            """
            CREATE TABLE invoices (
                invoice_id TEXT,
                vendor TEXT,
                hourly_rate REAL,
                hours REAL,
                billed_usd REAL
            )
            """
        )
        conn.executemany(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?)",
            [
                ("INV-1", "Acme Co", 125.0, 10.0, 1250.0),
                ("INV-2", "Acme Co", 200.0, 8.0, 1600.0),
            ],
        )
        conn.commit()
        conn.close()
        return docs_json, ledger_db

    def test_profile_ledger_and_page_screening(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            docs_json, ledger_db = self._build_fixture(Path(td))
            prof = profile_ledger_sqlite(ledger_db)
            self.assertIn("invoices", prof["tables"])
            self.assertEqual(prof["tables"]["invoices"]["row_count"], 2)
            col_names = [c["name"] for c in prof["tables"]["invoices"]["columns"]]
            self.assertIn("hourly_rate", col_names)

            corpus = DocumentCorpus.load(docs_json)
            flagged = screen_contract_pages(corpus, s1_backend="heuristic", page_threshold=0.0)
            self.assertIn("sample_msa.pdf", flagged)
            self.assertEqual(len(flagged["sample_msa.pdf"]), 2)

    def test_end_to_end_draft_auto_repair_and_100pct_clause_partition(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docs_json, ledger_db = self._build_fixture(tmp)
            out_rb = tmp / "draft_rulebook.json"

            # Stage 2 extract_llm returns 3 clauses (Pass 1 returns 2, Pass 2 finds the 3rd!)
            extract_llm = _MockLLM(
                [
                    {
                        "clauses": [
                            {
                                "clause_id": "C-01",
                                "clause_ref": "Section 3.2",
                                "title": "Hourly Rate Cap $150/hr",
                                "category": "rate_cap",
                                "doc": "sample_msa.pdf",
                                "pages": [1],
                                "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                "numeric_thresholds": {"max_hourly_rate": 150.0},
                                "condition_summary": "hourly_rate > 150.0",
                                "recommended_check_type": "sql_assertion",
                            },
                            {
                                "clause_id": "C-02",
                                "clause_ref": "Section 5.1",
                                "title": "15-Day Claim Notice Cutoff",
                                "category": "deadline",
                                "doc": "sample_msa.pdf",
                                "pages": [2],
                                "verbatim_quote": "Written claim notice must be submitted within 15 calendar days of the triggering event.",
                                "numeric_thresholds": {"notice_days": 15},
                                "condition_summary": "notice_date - event_date > 15",
                                "recommended_check_type": "cross_table_deadline",
                            },
                        ]
                    },
                    {
                        "missed_clauses": [
                            {
                                "clause_id": "C-03",
                                "clause_ref": "Section 7.4",
                                "title": "Hard Hats & Safety Signage",
                                "category": "site_safety",
                                "doc": "sample_msa.pdf",
                                "pages": [2],
                                "verbatim_quote": "Contractor shall maintain hard hats and safety signage at all work zones.",
                                "numeric_thresholds": {},
                                "condition_summary": "physical site safety requirement",
                                "recommended_check_type": "unmapped",
                            }
                        ]
                    },
                ]
            )

            # Stage 4 compile_llm intentionally makes a broken column typo on Round 0 (`bad_rate_col`),
            # AND omits C-03 from unmapped_clauses so we test BOTH auto-repair AND 100% clause partition!
            compile_llm = _MockLLM(
                [
                    {
                        "rulebook": {
                            "schema_version": "1.0",
                            "rulebook_id": "sample_msa_auto_v1",
                            "domain": "general_audit",
                            "title": "Sample MSA Draft",
                            "contract_doc": "sample_msa.pdf",
                            "rules": [
                                {
                                    "rule_id": "R-RATE-CAP",
                                    "title": "Hourly Rate Cap $150/hr",
                                    "category": "rate_cap",
                                    "severity": "high",
                                    "check_type": "sql_assertion",
                                    "sql": "SELECT invoice_id AS record_id, (bad_rate_col - 150.0) * hours AS overcharge_usd FROM invoices WHERE bad_rate_col > 150.0",
                                    "contract_citation": {
                                        "doc": "sample_msa.pdf",
                                        "clause_ref": "Section 3.2",
                                        "pages": [1],
                                        "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                    },
                                }
                            ],
                        },
                        "unmapped_clauses": [
                            {
                                "clause_id": "C-02",
                                "clause_ref": "Section 5.1",
                                "title": "15-Day Claim Notice Cutoff",
                                "doc": "sample_msa.pdf",
                                "pages": [2],
                                "verbatim_quote": "Written claim notice must be submitted within 15 calendar days of the triggering event.",
                                "reason": "No event_date / notice_date table in ingested ledger.",
                                "data_needed": "Notice log CSV",
                            }
                        ],
                    },
                    # Auto-repair Round 1 fixes `bad_rate_col` -> `hourly_rate`
                    {
                        "rulebook": {
                            "schema_version": "1.0",
                            "rulebook_id": "sample_msa_auto_v1",
                            "domain": "general_audit",
                            "title": "Sample MSA Draft",
                            "contract_doc": "sample_msa.pdf",
                            "rules": [
                                {
                                    "rule_id": "R-RATE-CAP",
                                    "title": "Hourly Rate Cap $150/hr",
                                    "category": "rate_cap",
                                    "severity": "high",
                                    "check_type": "sql_assertion",
                                    "sql": "SELECT invoice_id AS record_id, (hourly_rate - 150.0) * hours AS overcharge_usd FROM invoices WHERE hourly_rate > 150.0",
                                    "contract_citation": {
                                        "doc": "sample_msa.pdf",
                                        "clause_ref": "Section 3.2",
                                        "pages": [1],
                                        "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                    },
                                }
                            ],
                        }
                    },
                ]
            )

            draft = create_rulebook_draft(
                docs_json,
                ledger_db=ledger_db,
                s1_backend="heuristic",
                enable_vision=False,
                enable_second_pass=True,
                page_threshold=0.0,
                out_path=out_rb,
                extract_llm=extract_llm,
                compile_llm=compile_llm,
            )

            self.assertTrue(out_rb.is_file())
            self.assertEqual(draft.validation_errors, [])
            self.assertEqual(draft.stats.repair_rounds, 1)
            self.assertEqual(len(draft.atomic_clauses), 3)
            self.assertEqual(len(draft.rulebook["rules"]), 1)
            # C-02 was explicitly unmapped, AND C-03 was auto-surfaced by the 100% partition guarantee!
            unmapped_refs = {u.clause_ref for u in draft.unmapped_clauses}
            self.assertEqual(unmapped_refs, {"Section 5.1", "Section 7.4"})
            self.assertEqual(draft.coverage_summary["silently_dropped_clauses"], 0)
            self.assertEqual(draft.coverage_summary["page_coverage_pct"], 100.0)
            self.assertEqual(draft.coverage_summary["verified_rule_citations"], 1)

            # Running the auto-compiled rulebook catches INV-2 ($400 overcharge) with 0 FP!
            self.assertEqual(validate_rulebook(out_rb, ledger_db=ledger_db), [])
            audit = run_rulebook_audit(out_rb, ledger_db, docs_path=docs_json, s1_backend="heuristic")
            self.assertEqual(audit.failed_rules_count, 0)
            self.assertEqual(len(audit.findings), 1)
            self.assertEqual(audit.findings[0].record_id, "INV-2")
            self.assertAlmostEqual(audit.findings[0].overcharge_usd, 400.0, places=2)
            self.assertTrue(audit.findings[0].citation.verified)

    def test_mcp_create_rulebook_enforces_allowed_roots_and_forbids_env_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "allowed"
            outside = Path(td) / "outside"
            root.mkdir()
            outside.mkdir()
            srv = LocalHarnessMCPServer(allowed_roots=[root])
            with self.assertRaises(ValueError):
                srv.call_tool(
                    "create_rulebook",
                    {"docs_source": str(root / "docs.json"), "out_path": str(root / "rb.json"), "env_file": "/etc/passwd"},
                )
            with self.assertRaises(PermissionError):
                srv.call_tool(
                    "create_rulebook",
                    {"docs_source": str(outside / "docs.json"), "out_path": str(root / "rb.json")},
                )

    def test_universal_validator_guards_record_id_template_cols_and_grouping_invoice_col(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docs_json, ledger_db = self._build_fixture(tmp)
            # Add contract_number column to test non-invoice grouping key rejection
            conn = sqlite3.connect(ledger_db)
            conn.execute("ALTER TABLE invoices ADD COLUMN contract_number TEXT")
            conn.execute("UPDATE invoices SET contract_number = 'C-100'")
            conn.commit()
            conn.close()

            bad_rb = {
                "schema_version": "1.0",
                "rulebook_id": "bad_guards",
                "contract_doc": "sample_msa.pdf",
                "rules": [
                    {
                        "rule_id": "R-NO-RECORD-ID",
                        "check_type": "sql_assertion",
                        "contract_citation": {
                            "doc": "sample_msa.pdf",
                            "pages": [1],
                            "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                        },
                        "params": {
                            "source_table": "invoices",
                            "sql": "SELECT invoice_id, (hourly_rate - 150.0) AS overcharge_usd FROM invoices WHERE hourly_rate > 150",
                        },
                    },
                    {
                        "rule_id": "R-BAD-DUP-GROUPKEY",
                        "check_type": "duplicate_detector",
                        "contract_citation": {
                            "doc": "sample_msa.pdf",
                            "pages": [1],
                            "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                        },
                        "params": {
                            "table": "invoices",
                            "id_col": "invoice_id",
                            "vendor_col": "vendor",
                            "amount_col": "billed_usd",
                            "invoice_col": "contract_number",
                        },
                    },
                    {
                        "rule_id": "R-MISSING-TPL-COL",
                        "check_type": "s1_semantic_filter",
                        "contract_citation": {
                            "doc": "sample_msa.pdf",
                            "pages": [1],
                            "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                        },
                        "params": {
                            "table": "invoices",
                            "id_col": "invoice_id",
                            "candidate_sql": "SELECT invoice_id FROM invoices LIMIT 50",
                            "item_template": "{vendor} | {billed_usd}",
                            "statement": "Is this an unallowable expense?",
                        },
                    },
                    {
                        "rule_id": "R-BAD-SOURCE-ROW",
                        "check_type": "sql_assertion",
                        "contract_citation": {
                            "doc": "sample_msa.pdf",
                            "pages": [1],
                            "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                        },
                        "params": {
                            "source_table": "invoices",
                            "sql": "SELECT rowid AS record_id, 100.0 AS overcharge_usd FROM invoices",
                        },
                    },
                ],
            }
            errs = validate_rulebook(bad_rb, ledger_db=ledger_db)
            joined = "\n".join(errs)
            self.assertIn("record_id", joined)
            self.assertIn("recurring grouping key", joined)
            self.assertIn("item_template", joined)
            self.assertIn("LIMIT", joined)
            self.assertIn("internal row metadata", joined)

            # Runtime dry_run ALSO catches blank rendered S1 broadcast!
            audit_dry = run_rulebook_audit(bad_rb, ledger_db, docs_path=docs_json, s1_backend="heuristic", dry_run=True)
            s1_sum = next(rs for rs in audit_dry.rule_summaries if rs.rule_id == "R-MISSING-TPL-COL")
            self.assertIsNotNone(s1_sum.error)
            self.assertIn("missing or empty", s1_sum.error or "")

    def test_duplicate_detector_dedup_and_shared_section_ref_never_silently_dropped(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docs_json, ledger_db = self._build_fixture(tmp)
            # Two DISTINCT clauses sharing the exact same clause_ref ("Section 3.2")!
            extract_llm = _MockLLM(
                [
                    {
                        "clauses": [
                            {
                                "clause_id": "C-RATE",
                                "clause_ref": "Section 3.2",
                                "title": "Hourly Rate Cap",
                                "pages": [1],
                                "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                            },
                            {
                                "clause_id": "C-SAFETY",
                                "clause_ref": "Section 3.2",
                                "title": "Site Safety Requirement (same ref)",
                                "pages": [2],
                                "verbatim_quote": "Contractor shall maintain hard hats and safety signage at all work zones.",
                            },
                        ]
                    },
                    {"missed_clauses": []},
                ]
            )
            # Compiler emits TWO duplicate_detectors on `invoices` AND ignores C-SAFETY
            compile_llm = _MockLLM(
                [
                    {
                        "rulebook": {
                            "schema_version": "1.0",
                            "rulebook_id": "shared_ref_test",
                            "domain": "general_audit",
                            "contract_doc": "sample_msa.pdf",
                            "rules": [
                                {
                                    "rule_id": "R-RATE",
                                    "check_type": "sql_assertion",
                                    "contract_citation": {
                                        "doc": "sample_msa.pdf",
                                        "clause_ref": "Section 3.2",
                                        "pages": [1],
                                        "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                    },
                                    "params": {
                                        "source_table": "invoices",
                                        "sql": "SELECT invoice_id AS record_id, (hourly_rate - 150.0) * hours AS overcharge_usd FROM invoices WHERE hourly_rate > 150.0",
                                    },
                                },
                                {
                                    "rule_id": "R-DUP-1",
                                    "check_type": "duplicate_detector",
                                    "contract_citation": {
                                        "doc": "sample_msa.pdf",
                                        "clause_ref": "Section 3.2",
                                        "pages": [1],
                                        "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                    },
                                    "params": {
                                        "table": "invoices",
                                        "id_col": "invoice_id",
                                        "vendor_col": "vendor",
                                        "amount_col": "billed_usd",
                                    },
                                },
                                {
                                    "rule_id": "R-DUP-2",
                                    "check_type": "duplicate_detector",
                                    "contract_citation": {
                                        "doc": "sample_msa.pdf",
                                        "clause_ref": "Section 3.2",
                                        "pages": [1],
                                        "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                                    },
                                    "params": {
                                        "table": "invoices",
                                        "id_col": "invoice_id",
                                        "vendor_col": "vendor",
                                        "amount_col": "billed_usd",
                                    },
                                },
                            ],
                        },
                        "unmapped_clauses": [],
                    }
                ]
            )
            draft = create_rulebook_draft(
                docs_json,
                ledger_db=ledger_db,
                s1_backend="heuristic",
                enable_vision=False,
                enable_second_pass=True,
                page_threshold=0.0,
                extract_llm=extract_llm,
                compile_llm=compile_llm,
            )
            # Strictly at most 1 duplicate_detector per table!
            dup_rules = [r for r in draft.rulebook["rules"] if r.get("check_type") == "duplicate_detector"]
            self.assertEqual(len(dup_rules), 1)
            # C-SAFETY was NOT silently dropped despite sharing clause_ref="Section 3.2"!
            unm_ids = {u.clause_id for u in draft.unmapped_clauses}
            self.assertIn("C-SAFETY", unm_ids)

    def test_boilerplate_pattern_profiler_child_dup_suppression_and_runaway_sql_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            docs_json, _ = self._build_fixture(tmp)
            ledger_db = tmp / "big_ledger.sqlite"
            conn = sqlite3.connect(ledger_db)
            conn.execute(
                "CREATE TABLE invoices (invoice_id TEXT, vendor TEXT, amount_usd REAL, memo TEXT)"
            )
            conn.execute(
                "CREATE TABLE line_items (line_id TEXT, invoice_id TEXT, vendor TEXT, amount_usd REAL)"
            )
            inv_rows = [
                (f"INV-{i:04d}", "Acme", 100.0 + (i % 7), f"Routine monthly cycle {i % 12 + 1:02d} verified")
                for i in range(600)
            ]
            li_rows = [(f"LI-{i:04d}", f"INV-{i:04d}", "Acme", 100.0) for i in range(150)]
            conn.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?)", inv_rows)
            conn.executemany("INSERT INTO line_items VALUES (?, ?, ?, ?)", li_rows)
            conn.commit()
            conn.close()

            prof = profile_ledger_sqlite(ledger_db)
            memo_col = next(c for c in prof["tables"]["invoices"]["columns"] if c["name"] == "memo")
            bp = memo_col.get("dominant_boilerplate_pattern")
            self.assertIsNotNone(bp)
            self.assertEqual(bp["common_prefix"], "Routine monthly cycle ")
            self.assertGreaterEqual(bp["sample_share_pct"], 99.0)

            extract_llm = _MockLLM([
                {
                    "clauses": [
                        {
                            "clause_id": "C-01",
                            "clause_ref": "Section 3.2",
                            "title": "Rate Cap",
                            "pages": [1],
                            "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                        }
                    ]
                },
                {"missed_clauses": []},
            ])
            # Compiler emits: (1) parent invoices dup, (2) child line_items dup, (3) runaway SQL flagging 100% of 600 rows!
            rb_payload = {
                "rulebook": {
                    "schema_version": "1.0",
                    "rulebook_id": "guard_v42",
                    "domain": "general_audit",
                    "contract_doc": "sample_msa.pdf",
                    "rules": [
                        {
                            "rule_id": "R-PARENT-DUP",
                            "check_type": "duplicate_detector",
                            "contract_citation": {
                                "doc": "sample_msa.pdf",
                                "pages": [1],
                                "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                            },
                            "params": {
                                "table": "invoices",
                                "id_col": "invoice_id",
                                "vendor_col": "vendor",
                                "amount_col": "amount_usd",
                            },
                        },
                        {
                            "rule_id": "R-CHILD-DUP",
                            "check_type": "duplicate_detector",
                            "contract_citation": {
                                "doc": "sample_msa.pdf",
                                "pages": [1],
                                "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                            },
                            "params": {
                                "table": "line_items",
                                "id_col": "line_id",
                                "vendor_col": "vendor",
                                "amount_col": "amount_usd",
                            },
                        },
                        {
                            "rule_id": "R-RUNAWAY-SQL",
                            "check_type": "sql_assertion",
                            "contract_citation": {
                                "doc": "sample_msa.pdf",
                                "pages": [1],
                                "verbatim_quote": "Contractor hourly rates shall not exceed $150.00 per hour without prior written consent.",
                            },
                            "params": {
                                "source_table": "invoices",
                                "sql": "SELECT invoice_id AS record_id, amount_usd AS overcharge_usd FROM invoices WHERE amount_usd > 0",
                            },
                        },
                    ],
                },
                "unmapped_clauses": [],
            }
            # Return same runaway rule in repair too so post-repair safety guard must quarantine it!
            compile_llm = _MockLLM([rb_payload, rb_payload, rb_payload])
            draft = create_rulebook_draft(
                docs_json,
                ledger_db=ledger_db,
                s1_backend="heuristic",
                enable_vision=False,
                enable_second_pass=True,
                page_threshold=0.0,
                extract_llm=extract_llm,
                compile_llm=compile_llm,
            )
            by_id = {r["rule_id"]: r for r in draft.rulebook["rules"]}
            self.assertIs(by_id["R-CHILD-DUP"].get("enabled"), False)
            self.assertIn("child line-item table", by_id["R-CHILD-DUP"].get("description", ""))
            self.assertIs(by_id["R-RUNAWAY-SQL"].get("enabled"), False)
            self.assertIn("population-firing SQL rule", by_id["R-RUNAWAY-SQL"].get("description", ""))


if __name__ == "__main__":
    unittest.main()
