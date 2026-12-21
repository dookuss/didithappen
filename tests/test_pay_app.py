"""Tests for AIA G702/G703 Pay Application parsing, Code-Mode SQL rules, Draw-over-Draw audit & Dispute Memo."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from typing import Any

from harness.ingest import ingest_folder
from harness.offline_audit import create_rulebook_draft_offline_schema_driven
from harness.pay_app import detect_g703_table_map, extract_pay_apps_from_documents
from harness.proof_packet import render_proof_packet
from harness.rulebook import run_rulebook_audit


class _NoOpLLM:
    calls = 0
    input_tokens = 0
    output_tokens = 0

    def generate_json(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        return {}


def _make_minimal_pdf(pages: list[str], out_path: Path) -> None:
    """Create a real multi-page PDF binary using pure stdlib (parseable by `pdftotext -layout`)."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font (Courier monospace keeps layout columns crisp!)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kid_refs = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kid_refs}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>")

    for i, text in enumerate(pages):
        page_obj_num = 4 + 2 * i
        stream_obj_num = page_obj_num + 1
        lines = text.splitlines()
        stream_cmds = ["BT", "/F1 7 Tf", "24 580 Td", "10 TL"]
        for ln in lines:
            esc = ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_cmds.append(f"({esc}) Tj T*")
        stream_cmds.append("ET")
        stream_bytes = ("\n".join(stream_cmds) + "\n").encode("latin-1", errors="replace")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 792 612] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {stream_obj_num} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii") + stream_bytes + b"endstream"
        )

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    out_path.write_bytes(bytes(buf))


_GMP_CONTRACT_TEXT = """
MASTER CONSTRUCTION AGREEMENT (GMP)

ARTICLE 9 — APPLICATIONS FOR PAYMENT AND SCHEDULE OF VALUES
Section 9.1 Schedule of Values: Prior to the first Application for Payment, Contractor shall submit a Schedule of Values allocating the entire Guaranteed Maximum Price among the various portions of the Work. Each Application for Payment (AIA Document G702 and G703) shall accurately reflect work completed from previous applications, work completed this period, materials presently stored, and balance to finish. Total completed and stored to date for any line item shall not exceed the approved Scheduled Value without an executed Change Order.

Section 9.3 Retainage: Owner shall withhold ten (10) percent retainage on each progress payment until the Work is 50 percent complete, and thereafter five (5) percent retainage on remaining work completed.

Section 9.5 Cost Exclusions: Contractor home office overhead, corporate executive bonuses, and personal vehicle lease expenses are strictly non-reimbursable and excluded from the Cost of the Work.
""".strip()

_PA3_G702_PAGE = """
AIA DOCUMENT G702   APPLICATION AND CERTIFICATION FOR PAYMENT   APPLICATION NO.: 003
PROJECT: Highland Park Tower                                    PERIOD TO: 2026-03-31
1. ORIGINAL CONTRACT SUM                                        $1,000,000.00
2. Net change by Change Orders                                     $50,000.00
3. CONTRACT SUM TO DATE (Line 1 +/- 2)                          $1,050,000.00
4. TOTAL COMPLETED & STORED TO DATE                               $400,000.00
5. TOTAL RETAINAGE                                                 $40,000.00
6. TOTAL EARNED LESS RETAINAGE                                    $360,000.00
7. LESS PREVIOUS CERTIFICATES FOR PAYMENT                         $250,000.00
8. CURRENT PAYMENT DUE                                            $110,000.00
9. BALANCE TO FINISH, INCLUDING RETAINAGE                         $690,000.00
""".strip()

_PA3_G703_PAGE = """
AIA DOCUMENT G703   CONTINUATION SHEET   SCHEDULE OF VALUES     APPLICATION NO.: 003
ITEM NO  DESCRIPTION OF WORK             SCHEDULED VALUE  FROM PREVIOUS  THIS PERIOD  STORED MAT   TOTAL COMP     %      BALANCE      RETAINAGE
01-100   Concrete Foundations               $250,000.00    $100,000.00   $50,000.00       $0.00  $150,000.00   60.0%  $100,000.00   $13,750.00
02-200   Structural Steel                   $350,000.00    $100,000.00   $50,000.00       $0.00  $150,000.00   42.9%  $200,000.00   $15,000.00
03-300   MEP Rough-In                       $450,000.00     $50,000.00   $50,000.00       $0.00  $100,000.00   22.2%  $350,000.00   $10,000.00
         GRAND TOTAL                      $1,050,000.00    $250,000.00  $150,000.00       $0.00  $400,000.00   38.1%  $650,000.00   $38,750.00
""".strip()

# Pay App #4 plants 5 real-world errors:
# 1) G702 Cover Sheet Roll-up error: Earned (612,000) - Prev (360,000) = 252,000, but GC billed $275,000 (+$23k)
# 2) G702 vs G703 Cross-Foot mismatch: Cover claims $650,000 completed, SOV lines sum to $675,000 ($25k diff)
# 3) Line 01-100: Over-billed past Scheduled Value ($265,000 > $250,000 -> +$15k) + Draw-over-Draw tamper (PA3 closed at $150k, PA4 claims $165k prev!)
# 4) Line 02-200: Horizontal row math error ($150k + $60k + $0 = $210k, stated $230k -> +$20k) + Balance error
# 5) Line 03-300: Retainage shortfall (billed $180k @ 40% complete -> requires 10% = $18,000, withheld only $9,000 -> $9k shortfall)
_PA4_G702_PAGE = """
AIA DOCUMENT G702   APPLICATION AND CERTIFICATION FOR PAYMENT   APPLICATION NO.: 004
PROJECT: Highland Park Tower                                    PERIOD TO: 2026-04-30
1. ORIGINAL CONTRACT SUM                                        $1,000,000.00
2. Net change by Change Orders                                     $50,000.00
3. CONTRACT SUM TO DATE (Line 1 +/- 2)                          $1,050,000.00
4. TOTAL COMPLETED & STORED TO DATE                               $650,000.00
5. TOTAL RETAINAGE                                                 $38,000.00
6. TOTAL EARNED LESS RETAINAGE                                    $612,000.00
7. LESS PREVIOUS CERTIFICATES FOR PAYMENT                         $360,000.00
8. CURRENT PAYMENT DUE                                            $275,000.00
9. BALANCE TO FINISH, INCLUDING RETAINAGE                         $438,000.00
""".strip()

_PA4_G703_PAGE = """
AIA DOCUMENT G703   CONTINUATION SHEET   SCHEDULE OF VALUES     APPLICATION NO.: 004
ITEM NO  DESCRIPTION OF WORK             SCHEDULED VALUE  FROM PREVIOUS  THIS PERIOD  STORED MAT   TOTAL COMP     %      BALANCE      RETAINAGE
01-100   Concrete Foundations               $250,000.00    $165,000.00  $100,000.00       $0.00  $265,000.00  106.0%   -$15,000.00   $19,500.00
02-200   Structural Steel                   $350,000.00    $150,000.00   $60,000.00       $0.00  $230,000.00   65.7%   $140,000.00   $20,250.00
03-300   MEP Rough-In                       $450,000.00    $100,000.00   $80,000.00       $0.00  $180,000.00   40.0%   $270,000.00    $9,000.00
         GRAND TOTAL                      $1,050,000.00    $415,000.00  $240,000.00       $0.00  $675,000.00   64.3%   $395,000.00   $48,750.00
""".strip()


class TestAIAPayAppEndToEnd(unittest.TestCase):
    def test_detect_excel_g703_column_mapping(self) -> None:
        cols = [
            "item_no",
            "description_of_work",
            "scheduled_value",
            "work_from_previous_app",
            "this_period",
            "materials_presently_stored",
            "total_completed_and_stored",
            "balance_to_finish",
            "retainage",
        ]
        gm = detect_g703_table_map("draw_04_sov", cols)
        self.assertIsNotNone(gm)
        assert gm is not None
        self.assertEqual(gm.scheduled_col, "scheduled_value")
        self.assertEqual(gm.prev_col, "work_from_previous_app")
        self.assertEqual(gm.curr_col, "this_period")
        self.assertEqual(gm.stored_col, "materials_presently_stored")
        self.assertEqual(gm.total_col, "total_completed_and_stored")
        self.assertEqual(gm.balance_col, "balance_to_finish")
        self.assertEqual(gm.retainage_col, "retainage")

    def test_pdf_pay_apps_ingest_blackboard_audit_and_dispute_memo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw"
            ing_dir = root / "ingested"
            pkt_dir = root / "packet"
            raw_dir.mkdir()

            _make_minimal_pdf([_GMP_CONTRACT_TEXT], raw_dir / "Highland_GMP_Contract.pdf")
            _make_minimal_pdf([_PA3_G702_PAGE, _PA3_G703_PAGE], raw_dir / "PayApp_003.pdf")
            _make_minimal_pdf([_PA4_G702_PAGE, _PA4_G703_PAGE], raw_dir / "PayApp_004.pdf")

            ing = ingest_folder(raw_dir, ing_dir, ocr_scanned_pdfs=False)
            t_names = [t.table_name for t in ing.tables]
            self.assertIn("pay_app_summary", t_names)
            self.assertIn("pay_app_sov", t_names)

            conn = sqlite3.connect(ing.ledger_db_path)
            sum_cnt = conn.execute("SELECT COUNT(*) FROM pay_app_summary").fetchone()[0]
            sov_cnt = conn.execute("SELECT COUNT(*) FROM pay_app_sov").fetchone()[0]
            conn.close()
            self.assertEqual(sum_cnt, 2)
            self.assertEqual(sov_cnt, 6)

            # Run Offline O(log N) Blackboard + Code Mode Synthesizer
            draft = create_rulebook_draft_offline_schema_driven(
                ing.documents_db_path,
                ing.ledger_db_path,
                _NoOpLLM(),
                doc_names=["Highland_GMP_Contract.pdf"],
                s1_backend="heuristic",
            )
            self.assertEqual(draft.validation_errors, [])
            rule_ids = {r["rule_id"] for r in draft.rulebook["rules"]}
            self.assertIn("PA_G703_ROW_MATH_PAY_APP_SOV", rule_ids)
            self.assertIn("PA_G703_OVERBILLED_PAY_APP_SOV", rule_ids)
            self.assertIn("PA_G703_BALANCE_MATH_PAY_APP_SOV", rule_ids)
            self.assertIn("PA_G703_RETAINAGE_PAY_APP_SOV", rule_ids)
            self.assertIn("PA_DRAW_OVER_DRAW_TAMPER_PAY_APP_SOV", rule_ids)
            self.assertIn("PA_G702_COVER_ROLLUP_MATH", rule_ids)
            self.assertIn("PA_G702_VS_G703_CROSSFOOT", rule_ids)

            rb_path = root / "payapp_rulebook.json"
            rb_path.write_text(json.dumps(draft.rulebook, indent=2), encoding="utf-8")

            report = run_rulebook_audit(
                rb_path,
                ing.ledger_db_path,
                docs_path=ing.documents_db_path,
                s1_backend="heuristic",
            )
            self.assertEqual(report.failed_rules_count, 0)
            self.assertEqual(report.unverified_citations_count, 0)
            self.assertGreater(report.verified_citations_count, 0)

            by_cat = {f.category: f for f in report.findings}
            self.assertAlmostEqual(by_cat["pay_app_overbilling"].overcharge_usd, 15000.0, places=2)
            self.assertAlmostEqual(by_cat["draw_over_draw_mismatch"].overcharge_usd, 15000.0, places=2)
            self.assertAlmostEqual(by_cat["retainage_shortfall"].overcharge_usd, 9000.0, places=2)
            self.assertAlmostEqual(by_cat["pay_app_cover_math_error"].overcharge_usd, 23000.0, places=2)
            self.assertAlmostEqual(by_cat["pay_app_crossfoot_error"].overcharge_usd, 25000.0, places=2)

            # Render proof packet and verify 1-Click GC Dispute Memo button is present & CSP-safe
            paths = render_proof_packet(report, pkt_dir)
            html_txt = Path(paths["html"]).read_text(encoding="utf-8")
            self.assertIn("export-dispute-btn", html_txt)
            self.assertIn("PAYMENT APPLICATION / BILLING DISPUTE NOTICE", html_txt)
            self.assertIn("Content-Security-Policy", html_txt)


if __name__ == "__main__":
    unittest.main()
