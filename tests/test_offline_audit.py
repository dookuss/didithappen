"""Unit tests for the Schema-Driven O(log N) Blackboard Offline Audit Engine (`offline_audit.py`).

Runs 100% offline with zero GPU and zero network calls (using heuristic S1 + mock Ollama LLM).
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

from harness.offline_audit import (
    _extract_day_values,
    _extract_dollar_values,
    _extract_pct_values,
    _is_toc_unit,
    _pick_verbatim_quote,
    create_rulebook_draft_offline_schema_driven,
)
from harness.rulebook import DocumentCorpus, run_rulebook_audit, validate_rulebook
from harness.rulebook_creator import OllamaGenerateClient, create_rulebook_draft


class _MockOllamaLLM(OllamaGenerateClient):
    """Deterministic mock Ollama client that accepts candidate #1 for unit tests."""

    def __init__(self) -> None:
        super().__init__(model="ollama:mock-7b")

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        max_output_tokens: int = 512,
        thinking_level: str = "LOW",
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        return {"selected": [{"cand_id": 1, "accept": True, "title": "Verified Contractual Boundary"}]}

    def unload(self) -> None:
        return


class OfflineAuditEngineTests(unittest.TestCase):
    def _build_fixture(self, tmp: Path) -> tuple[Path, Path]:
        pages_path = tmp / "contract_pages.json"
        pages = [
            {
                "page": 1,
                "text": (
                    "Section 1.1 Billing Accuracy.\n"
                    "All invoices must reflect verified direct costs without duplication or arithmetic errors.\n"
                    "Vendor invoices shall not exceed the approved invoice cap established per work order.\n"
                ),
            },
            {
                "page": 2,
                "text": (
                    "Section 2.4 Notice of Claims.\n"
                    "Contractor must deliver written notice within thirty (30) calendar days of any claim event.\n"
                    "Section 2.5 Final Closeout.\n"
                    "Closeout packages may be audited for up to 60 days after project completion.\n"
                ),
            },
            {
                "page": 3,
                "text": (
                    "Section 3.2 Markup Ceiling.\n"
                    "Contractor overhead and fee markup on approved change orders shall not exceed 10% of direct cost.\n"
                    "Section 3.3 Excluded Expenses.\n"
                    "Home-office executive perks, luxury travel, country club memberships, and entertainment are excluded and not reimbursable.\n"
                ),
            },
        ]
        pages_path.write_text(json.dumps({"doc_id": "master_agreement.pdf", "pages": pages}), encoding="utf-8")

        db_path = tmp / "ledger.sqlite"
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE invoices (
                invoice_id TEXT,
                vendor_name TEXT,
                invoice_number TEXT,
                invoice_date TEXT,
                subtotal_usd REAL,
                tax_or_fee_usd REAL,
                billed_total_usd REAL,
                approved_cap_usd REAL
            )
            """
        )
        inv_rows = []
        for i in range(1, 31):
            sub = 2000.0 + i * 25.0
            tax = round(sub * 0.05, 2)
            tot = round(sub + tax, 2)
            cap = 4000.0
            if i == 10:
                tot = round(sub + tax + 550.0, 2)  # Arithmetic rollup trap
            if i == 20:
                sub = 4800.0
                tax = 240.0
                tot = 5040.0  # Col-vs-col approved_cap_usd trap
            inv_rows.append((f"INV-{i:03d}", f"Vendor {i}", f"V-{i:03d}", f"2026-01-{(i % 28) + 1:02d}", sub, tax, tot, cap))
        # Exact duplicate invoice trap
        inv_rows.append(("INV-031", "Vendor 4", "V-004", "2026-01-12", 2100.0, 105.0, 2205.0, 4000.0))
        conn.executemany("INSERT INTO invoices VALUES (?,?,?,?,?,?,?,?)", inv_rows)

        conn.execute(
            """
            CREATE TABLE amendments_or_claims (
                claim_id TEXT,
                event_date TEXT,
                notice_sent_date TEXT,
                base_amount_usd REAL,
                applied_pct REAL,
                claimed_amount_usd REAL
            )
            """
        )
        clm_rows = []
        for i in range(1, 31):
            ev = "2026-02-01"
            # Compliant bulk: 10..28 days (p95 = 28d). Two late traps: 48d and 67d!
            # The bloated 60-day clause must NOT beat the tight 30-day clause!
            if i == 29:
                nd = "2026-03-21"  # 48 days late (>30d, <60d)
            elif i == 30:
                nd = "2026-04-09"  # 67 days late (>30d, >60d)
            else:
                nd = f"2026-02-{10 + (i % 19):02d}"
            pct = 18.5 if i == 15 else 6.0 + (i % 4)
            base = 10000.0 + i * 100.0
            clm_rows.append((f"CLM-{i:03d}", ev, nd, base, pct, round(base * pct / 100.0, 2)))
        conn.executemany("INSERT INTO amendments_or_claims VALUES (?,?,?,?,?,?)", clm_rows)
        conn.commit()
        conn.close()
        return pages_path, db_path

    def test_number_and_verbatim_quote_extractors(self) -> None:
        self.assertEqual(_extract_day_values("within thirty (30) calendar days or 15 business days"), [30, 15])
        self.assertEqual(_extract_pct_values("markup shall not exceed 10% or 7.5 percent or two (2) percent of cost"), [10.0, 7.5, 2.0])
        self.assertEqual(_extract_dollar_values("cap of $2,000.00 and threshold $150,000"), [2000.0, 150000.0])

        with tempfile.TemporaryDirectory() as td:
            pages_path, _ = self._build_fixture(Path(td))
            corpus = DocumentCorpus.load(pages_path)
            raw_p2 = corpus._docs["master_agreement.pdf"][2]
            quote = _pick_verbatim_quote(raw_p2, corpus=corpus, doc="master_agreement.pdf", page=2, focus_val=30.0)
            self.assertIn("30", quote)
            self.assertFalse(quote.endswith("calenda"))  # Whole-word snap check

    def test_end_to_end_offline_schema_driven_catches_all_traps_with_zero_fp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pages_path, db_path = self._build_fixture(Path(td))
            mock_llm = _MockOllamaLLM()
            draft = create_rulebook_draft_offline_schema_driven(
                docs_source=pages_path,
                ledger_db=db_path,
                llm=mock_llm,
                s1_backend="heuristic",
            )
            self.assertEqual(draft.validation_errors, [])
            self.assertEqual(validate_rulebook(draft.rulebook, ledger_db=db_path), [])
            # Every compiled rule citation must verify 100% against DocumentCorpus
            self.assertEqual(
                draft.coverage_summary["verified_rule_citations"],
                draft.coverage_summary["rules_compiled"],
            )

            report = run_rulebook_audit(draft.rulebook, db_path, docs_path=pages_path, s1_backend="heuristic")
            caught = {f.record_id for f in report.findings}
            # Must catch ALL 6 traps across all 4 deterministic/boundary categories (including BOTH 48d & 67d late claims!)
            self.assertEqual(caught, {"INV-010", "INV-020", "INV-031", "CLM-015", "CLM-029", "CLM-030"})

    def test_create_rulebook_draft_routes_ollama_automatically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pages_path, db_path = self._build_fixture(Path(td))
            mock_llm = _MockOllamaLLM()
            draft = create_rulebook_draft(
                docs_source=pages_path,
                ledger_db=db_path,
                model="ollama:mock-7b",
                s1_backend="heuristic",
                compile_llm=mock_llm,
                extract_llm=mock_llm,
            )
            self.assertEqual(draft.rulebook.get("rulebook_id"), "offline_schema_driven_v2")
            self.assertEqual(draft.validation_errors, [])
            self.assertGreaterEqual(len(draft.rulebook.get("rules") or []), 4)

    def test_long_contract_toc_filter_and_tight_boundary_selection(self) -> None:
        """Ensure TOC dotted-leader pages are never cited and tighter limits (10%, 30d) beat looser earlier limits (15%, 45d)."""
        self.assertTrue(_is_toc_unit("TABLE OF CONTENTS\nARTICLE 6. FEES ............ 17\nSection 7.04 Revenue ........ 20"))
        self.assertFalse(_is_toc_unit("Section 8.01 Monthly progress payments shall include an admin fee not to exceed 10% of costs."))

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pages = [
                {
                    "page": 1,
                    "text": (
                        "TABLE OF CONTENTS\n"
                        "ARTICLE 6. BASE CASE FINANCIAL MODEL ................................ 17\n"
                        "Section 7.04 Revenue Sharing Payments ................................ 20\n"
                        "Section 7.05 Concession Fee .......................................... 21\n"
                    ),
                },
                {
                    "page": 2,
                    "text": (
                        "Section 4.02 Refinancing Gain.\n"
                        "The Developer will not achieve an Equity IRR greater than 15% from refinancing.\n"
                        "Within 45 days of non-monetary review, the Department may respond.\n"
                    ),
                },
                {
                    "page": 3,
                    "text": (
                        "Section 8.01 Progress Invoices and Admin Markup.\n"
                        "All progress invoices must reconcile accurately and not exceed approved caps.\n"
                        "Monthly progress payments include reasonable costs to administer the work not to exceed 10% of direct costs.\n"
                    ),
                },
                {
                    "page": 4,
                    "text": (
                        "Section 14.01 Compensation Event Notice.\n"
                        "Developer must deliver written notice within 30 days after the occurrence of a Compensation Event.\n"
                    ),
                },
            ]
            pages_path = tmp / "long_contract.json"
            pages_path.write_text(json.dumps({"doc_id": "long_contract.pdf", "pages": pages}), encoding="utf-8")

            # Build fixture ledger where compliant claims are <=27d and <=9.8%, while traps are >=48d and >=16%
            _, db_path = self._build_fixture(tmp)
            mock_llm = _MockOllamaLLM()
            draft = create_rulebook_draft_offline_schema_driven(
                docs_source=pages_path,
                ledger_db=db_path,
                llm=mock_llm,
                s1_backend="heuristic",
            )
            self.assertEqual(draft.validation_errors, [])
            for r in draft.rulebook["rules"]:
                cite = r["contract_citation"]
                self.assertNotIn(1, cite["pages"], f"Rule {r['rule_id']} cited TOC page 1!")
                self.assertNotIn("..........", cite["verbatim_quote"])
                if r["rule_id"].startswith("BB_DEADLINE_"):
                    self.assertIn("> 30", r["params"]["sql"])
                    self.assertEqual(cite["pages"], [4])
                if r["rule_id"].startswith("BB_CAP_"):
                    self.assertIn("> 10.01", r["params"]["sql"])
                    self.assertEqual(cite["pages"], [3])


if __name__ == "__main__":
    unittest.main()
