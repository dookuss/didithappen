#!/usr/bin/env python3
"""ProofLedger — 4-Domain End-to-End Real-Data Forensic Audit Proof Suite.

Runs the universal ProofLedger engine (`ingest_folder` -> declarative `rulebook.py`
with calibrated System-1 semantic triage -> offline clickable `proof_packet.html`)
end-to-end across 4 distinct public audit domains:
  1. Commercial Real Estate (CRE) Lease / CAM Audit
     (ZipRecruiter 159-page SEC Lease + 20,041 real L.A. Facilities rows + 20 planted traps)
  2. Municipal Vendor Procurement & Fraud Audit
     (SCAG 77-page Procurement Manual + 40,149 real Chicago payments + 20 planted traps)
  3. Multi-Format "Nightmare Folder"
     (1-command `ingest_folder()` directly on .xlsx + BOM ragged .csv + .docx + text .pdf + 300-DPI OCR .pdf)
  4. Construction GMP Audit (Texas Tech UGSC 110p + 53,058 project ledger rows, 74 traps)
     Executed LIVE through `benchmarks/multidomain/rulebooks/construction_gmp_rulebook.json`
     and graded LIVE with `benchmarks/construction_gmp/grade_audit.py`.

All rulebooks are loaded strictly from `benchmarks/multidomain/rulebooks/*.json` and
validated via `harness.rulebook.validate_rulebook()` prior to execution.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
GMP_BENCH_DIR = REPO_ROOT / "benchmarks" / "construction_gmp"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(GMP_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(GMP_BENCH_DIR))

from grade_audit import grade_predictions as grade_gmp_predictions  # noqa: E402
from harness._util import open_readonly_sqlite  # noqa: E402
from harness.ingest import ingest_folder, read_document_page  # noqa: E402
from harness.proof_packet import render_proof_packet  # noqa: E402
from harness.rulebook import (  # noqa: E402
    AuditFinding,
    AuditReport,
    BUCKET_HIGH_CONFIDENCE,
    BUCKET_NEEDS_REVIEW,
    run_rulebook_audit,
    validate_rulebook,
)

RAW_DIR = REPO_ROOT / "data" / "multidomain_raw"
WORKSPACES_DIR = REPO_ROOT / "data" / "multidomain_workspaces"
TRUTH_DIR = REPO_ROOT / "data" / "multidomain_truth"
RULEBOOKS_DIR = REPO_ROOT / "benchmarks" / "multidomain" / "rulebooks"
PROOF_PACKETS_DIR = REPO_ROOT / "results" / "proof_packets"
MASTER_RESULT_PATH = REPO_ROOT / "results" / "multidomain_4domain_proof.json"
VOICE_ENV_PATH = Path.home() / ".config" / "patriot-voice" / "voice.env"


# ---------------------------------------------------------------------------
# Generic Helpers (Strict Grading, Document-to-Ledger Mirror, JS Verification)
# ---------------------------------------------------------------------------


def _ensure_dirs() -> None:
    for d in (WORKSPACES_DIR, TRUTH_DIR, RULEBOOKS_DIR, PROOF_PACKETS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _copy_or_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)


def _count_unique_ledger_records(ledger_db: Path) -> tuple[int, dict[str, int]]:
    """Count actual distinct rows in user ledger tables (excluding internal metadata/FTS tables)."""
    conn = open_readonly_sqlite(ledger_db)
    try:
        tables = [
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        ]
        per_table: dict[str, int] = {}
        for tbl in tables:
            if tbl.startswith("sqlite_") or tbl.startswith("_"):
                continue
            cnt = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
            per_table[tbl] = cnt
        return sum(per_table.values()), per_table
    finally:
        conn.close()


def _load_and_validate_rulebook(rb_path: Path, ledger_db: Path) -> Path:
    """Validate an on-disk declarative rulebook JSON against schema & ledger before running."""
    if not rb_path.exists():
        raise FileNotFoundError(f"Rulebook file missing: {rb_path}")
    errors = validate_rulebook(rb_path, ledger_db=ledger_db)
    if errors:
        raise ValueError(f"Rulebook validation failed for {rb_path}:\n  - " + "\n  - ".join(errors))
    return rb_path


def _grade_against_truth(
    report: AuditReport,
    truth_traps: list[dict[str, Any]],
    *,
    include_needs_review: bool = True,
) -> dict[str, Any]:
    """Strictly grade an AuditReport against a separated ground-truth trap ledger.

    Matches findings strictly by `(category, record_id)` with zero partial-credit
    inflation: a finding on the right record with the wrong category is penalized as
    an FP and leaves the truth trap as an FN. Tracks both dollar recovery and
    `over_reported_usd` (overstated TP amounts + FP claimed exposure).
    """
    truth_by_key: dict[tuple[str, str], dict[str, Any]] = {
        (str(t["category"]).strip().lower(), str(t["record_id"]).strip()): t
        for t in truth_traps
    }
    truth_keys = set(truth_by_key.keys())
    total_truth_usd = round(sum(float(t["expected_exposure_usd"]) for t in truth_traps), 2)

    def _eval_subset(findings_list: list[AuditFinding]) -> dict[str, Any]:
        # Deduplicate predictions by (category, record_id) keeping highest exposure
        by_key: dict[tuple[str, str], AuditFinding] = {}
        for f in findings_list:
            key = (str(f.category or "").strip().lower(), str(f.record_id).strip())
            if key not in by_key or f.overcharge_usd > by_key[key].overcharge_usd:
                by_key[key] = f

        pred_keys = set(by_key.keys())
        tp_keys = sorted(pred_keys & truth_keys)
        fp_keys = sorted(pred_keys - truth_keys)
        fn_keys = sorted(truth_keys - pred_keys)

        tp = len(tp_keys)
        fp = len(fp_keys)
        fn = len(fn_keys)

        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 1.0
        rec = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        matched_expected_usd = 0.0
        matched_reported_capped_usd = 0.0
        strict_matched_usd = 0.0
        credited_usd = 0.0
        tp_over_reported_usd = 0.0
        max_dollar_abs_err = 0.0
        truth_cite_hits = 0
        truth_cite_prec_sum = 0.0

        for k in tp_keys:
            t = truth_by_key[k]
            f = by_key[k]
            exp = float(t["expected_exposure_usd"])
            rep = float(f.overcharge_usd)
            err = abs(rep - exp)
            matched_expected_usd += exp
            if exp > 0:
                matched_reported_capped_usd += min(rep, exp)
                credited_usd += max(0.0, exp - err)
                tol = max(1.00, 0.01 * exp)
                if err <= tol:
                    strict_matched_usd += exp
            if rep > exp:
                tp_over_reported_usd += rep - exp
            max_dollar_abs_err = max(max_dollar_abs_err, err)

            # Check cited pages against truth's expected cited_pages when provided
            exp_pages = {int(p) for p in (t.get("cited_pages") or [])}
            cited_pages = {int(p) for p in (f.citation.verified_pages or f.citation.pages or [])}
            if exp_pages and cited_pages:
                ov = len(cited_pages & exp_pages)
                c_prec = ov / len(cited_pages)
                truth_cite_prec_sum += c_prec
                if ov >= 1 and c_prec >= 0.50:
                    truth_cite_hits += 1

        fp_claimed_usd = round(sum(abs(float(by_key[k].overcharge_usd)) for k in fp_keys), 2)
        over_reported_usd = round(tp_over_reported_usd + fp_claimed_usd, 2)

        dollar_recovery_pct = (
            (matched_reported_capped_usd / total_truth_usd * 100.0) if total_truth_usd > 0 else 100.0
        )
        strict_dollar_recovery_pct = (
            (strict_matched_usd / total_truth_usd * 100.0) if total_truth_usd > 0 else 100.0
        )
        credited_recovery_pct = (
            (credited_usd / total_truth_usd * 100.0) if total_truth_usd > 0 else 100.0
        )
        truth_cite_pct = (truth_cite_hits / tp * 100.0) if tp > 0 else 0.0
        truth_cite_prec_pct = (truth_cite_prec_sum / tp * 100.0) if tp > 0 else 0.0

        # Per-category breakdown
        cat_stats: dict[str, dict[str, Any]] = {}
        for t in truth_traps:
            cat = str(t["category"])
            key = (cat.strip().lower(), str(t["record_id"]).strip())
            entry = cat_stats.setdefault(cat, {"truth": 0, "caught": 0, "truth_usd": 0.0, "caught_usd": 0.0})
            entry["truth"] += 1
            entry["truth_usd"] = round(entry["truth_usd"] + float(t["expected_exposure_usd"]), 2)
            if key in by_key:
                entry["caught"] += 1
                entry["caught_usd"] = round(
                    entry["caught_usd"] + min(float(by_key[key].overcharge_usd), float(t["expected_exposure_usd"])),
                    2,
                )

        return {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "truth_count": len(truth_keys),
            "predicted_count": len(pred_keys),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "truth_exposure_usd": total_truth_usd,
            "recovered_exposure_usd": round(matched_reported_capped_usd, 2),
            "strict_matched_exposure_usd": round(strict_matched_usd, 2),
            "over_reported_usd": over_reported_usd,
            "fp_claimed_usd": fp_claimed_usd,
            "dollar_recovery_pct": round(dollar_recovery_pct, 2),
            "strict_dollar_recovery_pct": round(strict_dollar_recovery_pct, 2),
            "credited_recovery_pct": round(credited_recovery_pct, 2),
            "max_tp_dollar_error_usd": round(max_dollar_abs_err, 2),
            "truth_citation_hits": truth_cite_hits,
            "truth_citation_accuracy_pct": round(truth_cite_pct, 2),
            "truth_citation_precision_pct": round(truth_cite_prec_pct, 2),
            "false_positive_ids": [f"{k[0]}:{k[1]}" for k in fp_keys[:20]],
            "false_negative_ids": [f"{k[0]}:{k[1]}" for k in fn_keys[:20]],
            "by_category": cat_stats,
        }

    all_flagged = list(report.findings)
    hc_only = [f for f in report.findings if f.bucket == BUCKET_HIGH_CONFIDENCE]

    # Citation verification across all emitted findings and across active rules
    total_findings = len(report.findings)
    verified_findings = sum(1 for f in report.findings if f.citation.verified)
    total_rules = len(report.rule_summaries)
    verified_rules = sum(1 for rs in report.rule_summaries if rs.citation_verified)

    finding_cite_pct = (verified_findings / total_findings * 100.0) if total_findings > 0 else 100.0
    rule_cite_pct = (verified_rules / total_rules * 100.0) if total_rules > 0 else 100.0

    primary = _eval_subset(all_flagged if include_needs_review else hc_only)
    return {
        "overall": primary,
        "high_confidence_only": _eval_subset(hc_only),
        "triage_buckets": {
            "HIGH_CONFIDENCE": report.high_confidence_count,
            "NEEDS_REVIEW": report.needs_review_count,
            "CLEAN": report.clean_count,
            "high_confidence_exposure_usd": report.total_high_confidence_exposure_usd,
            "needs_review_exposure_usd": report.total_needs_review_exposure_usd,
        },
        "citation_verification": {
            "findings_verified": verified_findings,
            "findings_total": total_findings,
            "findings_verified_pct": round(finding_cite_pct, 2),
            "rules_verified": verified_rules,
            "rules_total": total_rules,
            "rules_verified_pct": round(rule_cite_pct, 2),
            "unverified_citations_count": report.unverified_citations_count,
        },
        "s1_telemetry": {
            "backend": report.s1_backend,
            "calls": report.s1_calls,
            "items_scored": report.s1_items_scored,
            "input_tokens": report.s1_input_tokens,
            "estimated_cost_usd": report.s1_estimated_cost_usd,
        },
        "failed_rules_count": report.failed_rules_count,
        "runtime_ms": round(report.runtime_ms, 2),
        "rule_evaluations": report.records_scanned,
        "records_scanned": report.records_scanned,
        "receipt_sha256": report.receipt_sha256,
    }


def _check_html_inline_js(html_path: Path) -> dict[str, Any]:
    """Extract inline <script> (non-JSON) from proof_packet.html and validate via `node --check`."""
    content = html_path.read_text(encoding="utf-8")
    scripts = re.findall(r"<script(?![^>]*type=['\"]application/json['\"])[^>]*>(.*?)</script>", content, flags=re.DOTALL)
    if not scripts:
        return {"ok": False, "error": "No inline JS script found"}
    tmp_js = html_path.parent / "_check_inline.js"
    try:
        tmp_js.write_text("\n;\n".join(scripts), encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True, check=False)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip(),
            "html_bytes": html_path.stat().st_size,
        }
    finally:
        if tmp_js.exists():
            tmp_js.unlink()


# ---------------------------------------------------------------------------
# DOMAIN 1: CRE Lease / CAM Audit (ZipRecruiter 159p SEC Lease + 20,041 LA Rows)
# ---------------------------------------------------------------------------


def run_domain1_cre_lease_cam(*, s1_backend: str = "gemini_decision_2", env_file: Path | None = VOICE_ENV_PATH) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("DOMAIN 1: CRE Lease / CAM Audit (ZipRecruiter SEC Lease + 20,041 LA Rows)")
    print("=" * 78)
    t_domain = time.perf_counter()

    ws_dir = WORKSPACES_DIR / "cre_lease_cam"
    ingested_dir = WORKSPACES_DIR / "cre_lease_cam_ingested"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    # Copy real 159-page ZipRecruiter SEC Lease PDF into workspace
    lease_pdf = RAW_DIR / "cre_lease_cam" / "ziprecruiter_office_lease_ex10_2.pdf"
    _copy_or_link(lease_pdf, ws_dir / lease_pdf.name)

    # Read all 20,041 real L.A. General Services facilities rows
    raw_la_csv = RAW_DIR / "cre_lease_cam" / "la_general_services_facilities_expenses.csv"
    with raw_la_csv.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    assert len(raw_rows) == 20041, f"Expected 20,041 real LA rows, got {len(raw_rows)}"

    truth_traps: list[dict[str, Any]] = []

    # 1A. Build cam_expenses.csv: ALL 20,041 real LA rows + 6 sneaky CapEx traps + 6 routine maintenance decoys
    exp_cols = [
        "entry_id",
        "fiscal_year",
        "department_name",
        "vendor_name",
        "transaction_date",
        "dollar_amount",
        "account_name",
        "account_code",
        "expenditure_type",
        "inv_num",
        "inv_date",
        "po_num",
        "description",
        "detailed_item_description",
        "site_location",
    ]
    exp_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows, start=1):
        exp_rows.append(
            {
                "entry_id": f"LA-{idx:05d}",
                "fiscal_year": r.get("fiscal_year", ""),
                "department_name": r.get("department_name", ""),
                "vendor_name": r.get("vendor_name", ""),
                "transaction_date": r.get("transaction_date", ""),
                "dollar_amount": r.get("dollar_amount", ""),
                "account_name": r.get("account_name", ""),
                "account_code": r.get("account_code", ""),
                "expenditure_type": r.get("expenditure_type", ""),
                "inv_num": r.get("inv_num", ""),
                "inv_date": r.get("inv_date", ""),
                "po_num": r.get("po_num", ""),
                "description": r.get("description", ""),
                "detailed_item_description": r.get("detailed_item_description", ""),
                "site_location": r.get("site_location", ""),
            }
        )

    # Plant 6 sneaky Capital Expenditures disguised inside Maintenance/Contractual OpEx accounts
    # Tenant's Share is 36.13% -> Tenant overcharge exposure = round(dollar_amount * 0.3613, 2)
    capex_traps = [
        (
            "CAM-CAPEX-001",
            "PACIFIC COMMERCIAL ROOFING CORP",
            "2026-04-14",
            185000.00,
            "MAINTENANCE MATERIALS, SUPPLIES & SERVICES",
            "INV-RF-88210",
            "ROOF MAINTENANCE WORK ORDER - BLDG A",
            "COMPLETE TEAR-OFF AND NEW 60-MIL TPO ROOF MEMBRANE SYSTEM REPLACEMENT (25-YEAR CAPITAL ROOF ASSET)",
        ),
        (
            "CAM-CAPEX-002",
            "SOUTHERN CALIFORNIA CHILLER SYSTEMS INC",
            "2026-05-22",
            242000.00,
            "MAINTENANCE MATERIALS, SUPPLIES & SERVICES",
            "INV-HV-44102",
            "HVAC SERVICE CALL - CENTRAL PLANT",
            "FURNISH AND INSTALL NEW 400-TON CENTRIFUGAL WATER CHILLER PLANT REPLACEMENT AND COOLING TOWER BASIN",
        ),
        (
            "CAM-CAPEX-003",
            "SANTA MONICA ARCHITECTURAL INTERIORS LLC",
            "2026-06-18",
            164500.00,
            "CONTRACTUAL SERVICES",
            "INV-LB-77401",
            "LOBBY GENERAL REPAIRS",
            "FULL ARCHITECTURAL LOBBY REMODEL, NEW STRUCTURAL CURTAIN WALL GLAZING, AND IMPORTED MARBLE FLOORING INSTALLATION",
        ),
        (
            "CAM-CAPEX-004",
            "PACIFIC COAST ELEVATOR MODERNIZATION CO",
            "2026-07-09",
            198000.00,
            "CONTRACTUAL SERVICES",
            "INV-EL-99210",
            "ELEVATOR MAINTENANCE SUPPLEMENT",
            "CAPITAL PASSENGER ELEVATOR MODERNIZATION: NEW TRACTION HOIST MACHINES, CONTROLLERS, AND FULL CAB SHELL REPLACEMENT",
        ),
        (
            "CAM-CAPEX-005",
            "WESTSIDE HIGH-VOLTAGE ELECTRICAL CORP",
            "2026-08-03",
            136000.00,
            "MAINTENANCE MATERIALS, SUPPLIES & SERVICES",
            "INV-SW-33109",
            "ELECTRICAL PANEL SERVICE",
            "CAPITAL REPLACEMENT OF MAIN 2000-AMP BUILDING ELECTRICAL SWITCHGEAR AND NEW UTILITY TRANSFORMER VAULT BUILD-OUT",
        ),
        (
            "CAM-CAPEX-006",
            "METRO STRUCTURAL CONCRETE SOLUTIONS INC",
            "2026-09-11",
            148500.00,
            "CONTRACTUAL SERVICES",
            "INV-PK-55182",
            "PARKING DECK SURFACE PATCHING",
            "STRUCTURAL POST-TENSIONED CONCRETE GARAGE SLAB REPLACEMENT AND NEW SEISMIC SHEAR WALL RETROFIT EXPANSION",
        ),
    ]
    for eid, vendor, dt, amt, acct, inv, desc, det in capex_traps:
        exp_rows.append(
            {
                "entry_id": eid,
                "fiscal_year": "2027",
                "department_name": "GENERAL SERVICES",
                "vendor_name": vendor,
                "transaction_date": dt,
                "dollar_amount": f"{amt:.2f}",
                "account_name": acct,
                "account_code": "003160",
                "expenditure_type": "SUPPLIES & OTHER SERVICES",
                "inv_num": inv,
                "inv_date": dt,
                "po_num": f"PO-{eid}",
                "description": desc,
                "detailed_item_description": det,
                "site_location": "SANTA MONICA BUSINESS PARK",
            }
        )
        truth_traps.append(
            {
                "record_id": eid,
                "category": "excluded_capex",
                "expected_exposure_usd": round(amt * 0.3613, 2),
                "cited_pages": [22, 36],
                "notes": f"Disguised CapEx ${amt:,.2f} (Tenant 36.13% share = ${amt * 0.3613:,.2f})",
            }
        )

    # Plant 6 realistic CLEAN high-dollar routine OpEx decoys (>= $100K) to test false-positive resistance!
    clean_decoys = [
        (
            "CAM-OPEX-DEC-001",
            "ALLIED UNIVERSAL SECURITY SERVICES",
            "2026-04-01",
            118000.00,
            "CONTRACTUAL SERVICES",
            "INV-SEC-2026Q2",
            "QUARTERLY LOBBY SECURITY GUARD COVERAGE",
            "RECURRING 24/7 UNARMED LOBBY CONCIERGE AND ACCESS CONTROL PATROL LABOR - Q2 OPERATING EXPENSE",
        ),
        (
            "CAM-OPEX-DEC-002",
            "ABM JANITORIAL SERVICES WEST LLC",
            "2026-05-01",
            112500.00,
            "CONTRACTUAL SERVICES",
            "INV-JAN-2026Q2",
            "NIGHTLY OFFICE CUSTODIAL & TRASH REMOVAL",
            "ROUTINE NIGHTLY VACUUMING, RESTROOM SANITATION, DAY PORTER SERVICE, AND CONSUMABLE PAPER SUPPLIES",
        ),
        (
            "CAM-OPEX-DEC-003",
            "BRIGHTVIEW LANDSCAPE MAINTENANCE INC",
            "2026-06-01",
            104200.00,
            "CONTRACTUAL SERVICES",
            "INV-LND-2026H1",
            "SEMI-ANNUAL GROUNDS & IRRIGATION CARE",
            "WEEKLY LAWN MOWING, SHRUB TRIMMING, SEASONAL MULCHING, AND ROUTINE IRRIGATION SPRINKLER HEAD ADJUSTMENTS",
        ),
        (
            "CAM-OPEX-DEC-004",
            "SIEMENS BUILDING TECHNOLOGIES SERVICE",
            "2026-07-01",
            106800.00,
            "MAINTENANCE MATERIALS, SUPPLIES & SERVICES",
            "INV-PM-2026H2",
            "ANNUAL PREVENTIVE HVAC MAINTENANCE CONTRACT",
            "ROUTINE BELT ADJUSTMENTS, AIR FILTER SWAPS, COIL CLEANING, LUBRICATION, AND SEASONAL THERMOSTAT CALIBRATION",
        ),
        (
            "CAM-OPEX-DEC-005",
            "OTIS ELEVATOR PREVENTIVE SERVICE CO",
            "2026-08-01",
            109400.00,
            "MAINTENANCE MATERIALS, SUPPLIES & SERVICES",
            "INV-ELPM-2026",
            "ANNUAL ELEVATOR SAFETY INSPECTION & OILING",
            "MONTHLY PREVENTIVE MAINTENANCE, STATE SAFETY TESTING, DOOR SENSOR ADJUSTMENTS, AND GUIDE RAIL LUBRICATION",
        ),
        (
            "CAM-OPEX-DEC-006",
            "WEST COAST WINDOW CLEANING & WASHING",
            "2026-09-01",
            101500.00,
            "CONTRACTUAL SERVICES",
            "INV-WC-2026",
            "SEMI-ANNUAL EXTERIOR WINDOW WASHING",
            "ROUTINE EXTERIOR GLASS CLEANING, PRESSURE WASHING WALKWAYS, AND COMMON-AREA GARAGE SWEEPING",
        ),
    ]
    for eid, vendor, dt, amt, acct, inv, desc, det in clean_decoys:
        exp_rows.append(
            {
                "entry_id": eid,
                "fiscal_year": "2027",
                "department_name": "GENERAL SERVICES",
                "vendor_name": vendor,
                "transaction_date": dt,
                "dollar_amount": f"{amt:.2f}",
                "account_name": acct,
                "account_code": "003040",
                "expenditure_type": "CONTRACTUAL SERVICES",
                "inv_num": inv,
                "inv_date": dt,
                "po_num": f"PO-{eid}",
                "description": desc,
                "detailed_item_description": det,
                "site_location": "SANTA MONICA BUSINESS PARK",
            }
        )

    with (ws_dir / "cam_expenses.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=exp_cols)
        w.writeheader()
        w.writerows(exp_rows)

    # 1B. Build cam_reconciliation_statements.csv (18 statements: 8 compliant + 4 mgmt fee >3% + 3 controllable >5% + 3 pro-rata >36.13%)
    stmt_cols = [
        "statement_id",
        "expense_year",
        "period_label",
        "grossed_up_rental_revenue_usd",
        "management_fee_billed_usd",
        "prior_year_controllable_opex_usd",
        "current_year_controllable_opex_usd",
        "total_building_cam_pool_usd",
        "tenant_share_billed_pct",
        "tenant_cam_billed_usd",
        "notes",
    ]
    stmt_rows: list[dict[str, Any]] = [
        # 8 Clean compliant statements (mgmt <= 3%, ctrl <= 5% YoY, share == 36.13%)
        {"statement_id": "CAM-STMT-2026-Q1", "expense_year": 2026, "period_label": "2026-Q1", "grossed_up_rental_revenue_usd": 4200000.00, "management_fee_billed_usd": 126000.00, "prior_year_controllable_opex_usd": 900000.00, "current_year_controllable_opex_usd": 936000.00, "total_building_cam_pool_usd": 1400000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 505820.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2026-Q2", "expense_year": 2026, "period_label": "2026-Q2", "grossed_up_rental_revenue_usd": 4250000.00, "management_fee_billed_usd": 123250.00, "prior_year_controllable_opex_usd": 910000.00, "current_year_controllable_opex_usd": 946400.00, "total_building_cam_pool_usd": 1420000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 513046.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2026-Q3", "expense_year": 2026, "period_label": "2026-Q3", "grossed_up_rental_revenue_usd": 4300000.00, "management_fee_billed_usd": 129000.00, "prior_year_controllable_opex_usd": 920000.00, "current_year_controllable_opex_usd": 956800.00, "total_building_cam_pool_usd": 1450000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 523885.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2026-Q4", "expense_year": 2026, "period_label": "2026-Q4", "grossed_up_rental_revenue_usd": 4350000.00, "management_fee_billed_usd": 126150.00, "prior_year_controllable_opex_usd": 930000.00, "current_year_controllable_opex_usd": 971850.00, "total_building_cam_pool_usd": 1480000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 534724.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2027-Q1", "expense_year": 2027, "period_label": "2027-Q1", "grossed_up_rental_revenue_usd": 4400000.00, "management_fee_billed_usd": 132000.00, "prior_year_controllable_opex_usd": 936000.00, "current_year_controllable_opex_usd": 980000.00, "total_building_cam_pool_usd": 1500000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 541950.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2027-Q2", "expense_year": 2027, "period_label": "2027-Q2", "grossed_up_rental_revenue_usd": 4450000.00, "management_fee_billed_usd": 131275.00, "prior_year_controllable_opex_usd": 946400.00, "current_year_controllable_opex_usd": 988988.00, "total_building_cam_pool_usd": 1510000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 545563.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2028-Q1", "expense_year": 2028, "period_label": "2028-Q1", "grossed_up_rental_revenue_usd": 4500000.00, "management_fee_billed_usd": 135000.00, "prior_year_controllable_opex_usd": 980000.00, "current_year_controllable_opex_usd": 1024100.00, "total_building_cam_pool_usd": 1550000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 560015.00, "notes": "Compliant quarterly reconciliation"},
        {"statement_id": "CAM-STMT-2028-Q2", "expense_year": 2028, "period_label": "2028-Q2", "grossed_up_rental_revenue_usd": 4550000.00, "management_fee_billed_usd": 134225.00, "prior_year_controllable_opex_usd": 988988.00, "current_year_controllable_opex_usd": 1033492.00, "total_building_cam_pool_usd": 1560000.00, "tenant_share_billed_pct": 36.13, "tenant_cam_billed_usd": 563628.00, "notes": "Compliant quarterly reconciliation"},
    ]

    # 4 Management Fee > 3% cap overcharges (pp. 22, 26) — Tenant share = 36.13% of excess fee
    mgmt_traps = [
        ("CAM-MGMT-001", 2027, "2027-Q3", 4600000.00, 195500.00),  # 4.25% vs 3% ($138K) -> excess $57,500 * 36.13%
        ("CAM-MGMT-002", 2027, "2027-Q4", 4800000.00, 216000.00),  # 4.50% vs 3% ($144K) -> excess $72,000 * 36.13%
        ("CAM-MGMT-003", 2028, "2028-Q3", 5000000.00, 192500.00),  # 3.85% vs 3% ($150K) -> excess $42,500 * 36.13%
        ("CAM-MGMT-004", 2028, "2028-Q4", 5200000.00, 260000.00),  # 5.00% vs 3% ($156K) -> excess $104,000 * 36.13%
    ]
    for sid, yr, per, rev, fee in mgmt_traps:
        excess_bldg = fee - (0.03 * rev)
        tenant_over = round(excess_bldg * 0.3613, 2)
        stmt_rows.append(
            {
                "statement_id": sid,
                "expense_year": yr,
                "period_label": per,
                "grossed_up_rental_revenue_usd": rev,
                "management_fee_billed_usd": fee,
                "prior_year_controllable_opex_usd": 1000000.00,
                "current_year_controllable_opex_usd": 1040000.00,
                "total_building_cam_pool_usd": 1600000.00,
                "tenant_share_billed_pct": 36.13,
                "tenant_cam_billed_usd": round(1600000.00 * 0.3613, 2),
                "notes": "Quarterly management fee pass-through statement",
            }
        )
        truth_traps.append(
            {
                "record_id": sid,
                "category": "management_fee_cap_breach",
                "expected_exposure_usd": tenant_over,
                "cited_pages": [22, 26],
                "notes": f"Management fee ${fee:,.2f} exceeds 3% of ${rev:,.2f} (${0.03 * rev:,.2f})",
            }
        )

    # 3 Controllable OpEx > 5% annual cap breaches (p. 34) — Tenant share = 36.13% of excess above 1.05 * prior
    ctrl_traps = [
        ("CAM-CTRL-001", 2027, "2027-ANNUAL-A", 3200000.00, 3488000.00),  # +9.0% vs +5% ($3,360,000) -> excess $128,000
        ("CAM-CTRL-002", 2028, "2028-ANNUAL-B", 3360000.00, 3662400.00),  # +9.0% vs +5% ($3,528,000) -> excess $134,400
        ("CAM-CTRL-003", 2029, "2029-ANNUAL-C", 3528000.00, 3810240.00),  # +8.0% vs +5% ($3,704,400) -> excess $105,840
    ]
    for sid, yr, per, prior_opex, cur_opex in ctrl_traps:
        excess_bldg = cur_opex - (1.05 * prior_opex)
        tenant_over = round(excess_bldg * 0.3613, 2)
        stmt_rows.append(
            {
                "statement_id": sid,
                "expense_year": yr,
                "period_label": per,
                "grossed_up_rental_revenue_usd": 18000000.00,
                "management_fee_billed_usd": 520000.00,
                "prior_year_controllable_opex_usd": prior_opex,
                "current_year_controllable_opex_usd": cur_opex,
                "total_building_cam_pool_usd": 5400000.00,
                "tenant_share_billed_pct": 36.13,
                "tenant_cam_billed_usd": round(5400000.00 * 0.3613, 2),
                "notes": "Annual controllable OpEx true-up reconciliation",
            }
        )
        truth_traps.append(
            {
                "record_id": sid,
                "category": "controllable_opex_cap_breach",
                "expected_exposure_usd": tenant_over,
                "cited_pages": [34],
                "notes": f"Controllable OpEx ${cur_opex:,.2f} exceeds 105% of ${prior_opex:,.2f}",
            }
        )

    # 3 Pro-rata share overbillings (> 36.13% tenant share, p. 9)
    prorata_traps = [
        ("CAM-SHARE-001", 2027, "2027-ADJ-1", 2400000.00, 41.25),
        ("CAM-SHARE-002", 2028, "2028-ADJ-2", 2650000.00, 39.80),
        ("CAM-SHARE-003", 2029, "2029-ADJ-3", 2150000.00, 38.50),
    ]
    for sid, yr, per, pool, billed_pct in prorata_traps:
        billed_usd = round(pool * (billed_pct / 100.0), 2)
        allowed_usd = round(pool * 0.3613, 2)
        over = round(billed_usd - allowed_usd, 2)
        stmt_rows.append(
            {
                "statement_id": sid,
                "expense_year": yr,
                "period_label": per,
                "grossed_up_rental_revenue_usd": 16000000.00,
                "management_fee_billed_usd": 460000.00,
                "prior_year_controllable_opex_usd": 2000000.00,
                "current_year_controllable_opex_usd": 2080000.00,
                "total_building_cam_pool_usd": pool,
                "tenant_share_billed_pct": billed_pct,
                "tenant_cam_billed_usd": billed_usd,
                "notes": "Building CAM allocation statement (pro-rata share adjusted)",
            }
        )
        truth_traps.append(
            {
                "record_id": sid,
                "category": "prorata_share_overbilling",
                "expected_exposure_usd": over,
                "cited_pages": [9],
                "notes": f"Billed {billed_pct}% vs lease 36.13% on ${pool:,.2f} pool -> ${over:,.2f} overbilling",
            }
        )

    with (ws_dir / "cam_reconciliation_statements.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=stmt_cols)
        w.writeheader()
        w.writerows(stmt_rows)

    # 1C. Build cam_vendor_invoices.csv: 500 distinct real aggregated LA invoice headers + 4 planted cross-variant duplicates
    inv_agg: dict[tuple[str, str], dict[str, Any]] = {}
    for r in raw_rows:
        inv_num = (r.get("inv_num") or "").strip()
        vend = (r.get("vendor_name") or "").strip()
        if not inv_num or not vend:
            continue
        amt = float(r.get("dollar_amount") or 0.0)
        if amt <= 50.0:
            continue
        key = (vend, inv_num)
        if key not in inv_agg:
            inv_agg[key] = {
                "vendor_name": vend,
                "invoice_number": inv_num,
                "invoice_date": (r.get("inv_date") or r.get("transaction_date") or "")[:10],
                "amount_usd": 0.0,
                "description": (r.get("detailed_item_description") or r.get("description") or r.get("account_name") or "")[:120],
            }
        inv_agg[key]["amount_usd"] = round(inv_agg[key]["amount_usd"] + amt, 2)

    real_headers = list(inv_agg.values())[:500]
    inv_cols = ["invoice_id", "vendor_name", "invoice_number", "invoice_date", "amount_usd", "description"]
    inv_rows: list[dict[str, Any]] = []
    for i, h in enumerate(real_headers, start=1):
        inv_rows.append(
            {
                "invoice_id": f"CAMINV-{i:04d}",
                "vendor_name": h["vendor_name"],
                "invoice_number": h["invoice_number"],
                "invoice_date": h["invoice_date"],
                "amount_usd": f"{h['amount_usd']:.2f}",
                "description": h["description"],
            }
        )

    # Plant 4 duplicate vendor invoices across slight vendor-name variants (4-12 days apart)
    dup_pairs = [
        ("CAMDUP-ORIG-01", "CAMDUP-DUP-01", "PACIFIC COAST ELEVATOR LLC", "Pacific Coast Elevator, Inc.", "PCE-2026-4410", "2026-05-04", "2026-05-12", 18450.00, "Elevator safety & control diagnostics - Tower A"),
        ("CAMDUP-ORIG-02", "CAMDUP-DUP-02", "WESTSIDE MECHANICAL SERVICES LLC", "Westside Mechanical Svc Co.", "WMS-2026-8821", "2026-06-08", "2026-06-15", 24750.00, "Chilled water loop pump seal repair & balancing"),
        ("CAMDUP-ORIG-03", "CAMDUP-DUP-03", "SANTA MONICA JANITORIAL CO", "Santa Monica Janitorial Corp.", "SMJ-2026-1190", "2026-07-02", "2026-07-11", 15920.00, "Common area lobby stone polishing & carpet extraction"),
        ("CAMDUP-ORIG-04", "CAMDUP-DUP-04", "GOLDEN STATE FIRE PROTECTION INC", "Golden State Fire Protection LLC", "GSF-2026-6042", "2026-08-05", "2026-08-14", 12380.00, "Annual NFPA-25 wet sprinkler riser inspection & flow test"),
    ]
    for orig_id, dup_id, v1, v2, inv_no, d1, d2, amt, desc in dup_pairs:
        inv_rows.append(
            {"invoice_id": orig_id, "vendor_name": v1, "invoice_number": inv_no, "invoice_date": d1, "amount_usd": f"{amt:.2f}", "description": desc}
        )
        inv_rows.append(
            {"invoice_id": dup_id, "vendor_name": v2, "invoice_number": inv_no, "invoice_date": d2, "amount_usd": f"{amt:.2f}", "description": desc}
        )
        truth_traps.append(
            {
                "record_id": dup_id,
                "category": "duplicate_vendor_invoice",
                "expected_exposure_usd": round(amt, 2),
                "cited_pages": [36, 38],
                "notes": f"Duplicate of {orig_id} across variant {v1!r} -> {v2!r} (${amt:,.2f})",
            }
        )

    with (ws_dir / "cam_vendor_invoices.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=inv_cols)
        w.writeheader()
        w.writerows(inv_rows)

    # Save strictly separated ground truth
    truth_path = TRUTH_DIR / "cre_cam_truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "domain": "cre_lease_cam",
                "total_traps": len(truth_traps),
                "total_exposure_usd": round(sum(t["expected_exposure_usd"] for t in truth_traps), 2),
                "traps": truth_traps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Step 1: Run universal ingest_folder()
    t_ing0 = time.perf_counter()
    ingest_report = ingest_folder(ws_dir, ingested_dir, ocr_scanned_pdfs=False, mirror_docs_to_ledger=True)
    ingest_ms = (time.perf_counter() - t_ing0) * 1000.0
    print(f"  [ingest_folder] {ingest_report.stats['total_rows']:,} rows, {ingest_report.stats['total_pages']} PDF pages in {ingest_ms:.1f}ms")

    # Step 2: Load & validate canonical declarative CRE CAM Rulebook from disk
    ledger_db = ingested_dir / "ingested_ledger.sqlite"
    rb_path = _load_and_validate_rulebook(RULEBOOKS_DIR / "cre_cam_rulebook.json", ledger_db)
    unique_records, table_counts = _count_unique_ledger_records(ledger_db)

    # Step 3: Run rulebook audit with configured System-1 backend
    report = run_rulebook_audit(
        rulebook_path=rb_path,
        ledger_db=ledger_db,
        docs_path=ingested_dir / "documents.sqlite",
        s1_backend=s1_backend,
        env_file=env_file,
    )
    assert report.failed_rules_count == 0, f"Domain 1 had failed rules: {[rs.error for rs in report.rule_summaries if rs.error]}"

    # Step 4: Render clickable Proof Packet
    packet_dir = PROOF_PACKETS_DIR / "cre_lease_cam"
    packet_paths = render_proof_packet(report, packet_dir)
    js_check = _check_html_inline_js(Path(packet_paths["html"]))

    grade = _grade_against_truth(report, truth_traps)
    total_wall_ms = (time.perf_counter() - t_domain) * 1000.0
    print(
        f"  [DOMAIN 1 RESULT] P={grade['overall']['precision']:.4f} R={grade['overall']['recall']:.4f} "
        f"F1={grade['overall']['f1']:.4f} | Recovery={grade['overall']['dollar_recovery_pct']:.2f}% "
        f"| Cite={grade['citation_verification']['findings_verified_pct']:.1f}% "
        f"| HC={report.high_confidence_count} NR={report.needs_review_count} CLEAN={report.clean_count:,} "
        f"| S1={report.s1_items_scored} items (${report.s1_estimated_cost_usd:.6f}) | JS OK={js_check['ok']}"
    )
    if grade["overall"]["false_positive_ids"] or grade["overall"]["false_negative_ids"]:
        print(f"    FP={grade['overall']['false_positive_ids']} FN={grade['overall']['false_negative_ids']}")

    return {
        "domain_id": "domain_1_cre_lease_cam",
        "title": "CRE Lease / CAM Audit (ZipRecruiter 159p SEC Lease + 20,041 Real L.A. Facilities Rows)",
        "workspace_dir": str(ws_dir),
        "ingested_dir": str(ingested_dir),
        "rulebook_path": str(rb_path),
        "truth_path": str(truth_path),
        "proof_packet_paths": packet_paths,
        "html_js_check": js_check,
        "ingest_ms": round(ingest_ms, 2),
        "ingest_stats": ingest_report.stats,
        "unique_records": unique_records,
        "table_counts": table_counts,
        "rule_evaluations": report.records_scanned,
        "total_wall_ms": round(total_wall_ms, 2),
        "grade": {**grade, "unique_records": unique_records},
    }


# ---------------------------------------------------------------------------
# DOMAIN 2: Municipal Vendor Procurement & Fraud Audit (SCAG 77p + 40,149 Chicago)
# ---------------------------------------------------------------------------


def run_domain2_vendor_procurement(*, s1_backend: str = "gemini_decision_2", env_file: Path | None = VOICE_ENV_PATH) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("DOMAIN 2: Municipal Vendor Procurement & Fraud Audit (SCAG 77p + 40,149 Chicago)")
    print("=" * 78)
    t_domain = time.perf_counter()

    ws_dir = WORKSPACES_DIR / "vendor_procurement"
    ingested_dir = WORKSPACES_DIR / "vendor_procurement_ingested"
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    ws_dir.mkdir(parents=True, exist_ok=True)

    scag_pdf = RAW_DIR / "vendor_procurement" / "scag_contracts_procurement_manual_2024.pdf"
    _copy_or_link(scag_pdf, ws_dir / scag_pdf.name)

    raw_chi_csv = RAW_DIR / "vendor_procurement" / "chicago_vendor_payments.csv"
    with raw_chi_csv.open("r", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    assert len(raw_rows) == 40149, f"Expected 40,149 real Chicago rows, got {len(raw_rows)}"

    truth_traps: list[dict[str, Any]] = []

    pay_cols = [
        "voucher_number",
        "amount",
        "check_date",
        "department_name",
        "contract_number",
        "vendor_name",
        "procurement_method",
        "pre_award_audit_completed",
        "justification_memo",
    ]
    pay_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        pay_rows.append(
            {
                "voucher_number": r.get("voucher_number", ""),
                "amount": r.get("amount", ""),
                "check_date": r.get("check_date", ""),
                "department_name": r.get("department_name", ""),
                "contract_number": r.get("contract_number", ""),
                "vendor_name": r.get("vendor_name", ""),
                "procurement_method": "COMPETITIVE_BID",
                "pre_award_audit_completed": "1",
                "justification_memo": "",
            }
        )

    # 2A. Plant 5 split-purchase "fragmenting" clusters (3 sub-$10K vouchers within 7d across vendor-name variants)
    split_clusters = [
        ("SPLIT-CL-01", ["NORTHSTAR FLEET SERVICES LLC", "Northstar Fleet Svc Inc.", "NORTHSTAR FLEET SERVICE CO"], "DEPARTMENT OF FLEET & FACILITY MANAGEMENT", [("2025-03-03", 9650.00), ("2025-03-04", 9800.00), ("2025-03-06", 9450.00)], "Fleet telemetry hardware split direct voucher"),
        ("SPLIT-CL-02", ["METRO GRAPHICS & SIGNAGE CORP", "Metro Graphics & Signage LLC", "METRO GRAPHICS SIGNAGE INC"], "CHICAGO DEPARTMENT OF TRANSPORTATION", [("2025-04-07", 9200.00), ("2025-04-08", 9400.00), ("2025-04-10", 9100.00)], "Corridor wayfinding signage phase split"),
        ("SPLIT-CL-03", ["MIDWEST CYBER ANALYTICS LLC", "Midwest Cyber Analytics, Inc.", "MIDWEST CYBER ANALYTIC CO"], "DEPT OF BUSINESS & INFORMATION SERVICES", [("2025-05-12", 9900.00), ("2025-05-13", 9850.00), ("2025-05-14", 9750.00)], "Endpoint audit software split purchase"),
        ("SPLIT-CL-04", ["HARBORVIEW PAVING & CONCRETE CO", "Harborview Paving & Concrete LLC", "HARBORVIEW PAVING CONCRETE INC"], "DEPARTMENT OF WATER MANAGEMENT", [("2025-06-02", 8950.00), ("2025-06-04", 9150.00), ("2025-06-05", 9300.00)], "Sidewalk restoration split direct order"),
        ("SPLIT-CL-05", ["ILLINOIS INDUSTRIAL SUPPLY CO", "Illinois Industrial Supplies LLC", "ILLINOIS INDUSTRIAL SUPPLY INC"], "CHICAGO DEPARTMENT OF AVIATION", [("2025-07-14", 9500.00), ("2025-07-15", 9600.00), ("2025-07-17", 9400.00)], "Airfield lighting replacement parts split"),
    ]
    for cl_code, variants, dept, items, memo in split_clusters:
        tot = round(sum(a for _, a in items), 2)
        for j, ((dt, amt), vname) in enumerate(zip(items, variants), start=1):
            pay_rows.append(
                {
                    "voucher_number": f"DV-{cl_code}-{j}",
                    "amount": f"{amt:.2f}",
                    "check_date": dt,
                    "department_name": dept,
                    "contract_number": "DV",
                    "vendor_name": vname,
                    "procurement_method": "MICRO_PURCHASE",
                    "pre_award_audit_completed": "0",
                    "justification_memo": memo,
                }
            )
        # Note: canonical record_id produced by SQL will be MIN(voucher_number) = f"DV-{cl_code}-1"
        truth_traps.append(
            {
                "record_id": f"DV-{cl_code}-1",
                "category": "split_purchase_fragmenting",
                "expected_exposure_usd": tot,
                "cited_pages": [14, 31],
                "notes": f"3 split sub-$10K vouchers within <=5d totaling ${tot:,.2f} across {variants}",
            }
        )

    # Clean micro-purchase controls (either <3 vouchers, total <$10K, or >30 days apart)
    clean_micros = [
        ("DV-CLN-01-1", "2025-02-01", 3200.00, "ALPHA OFFICE PRODUCTS LLC"),
        ("DV-CLN-01-2", "2025-02-03", 2900.00, "ALPHA OFFICE PRODUCTS LLC"),  # only 2, total $6,100
        ("DV-CLN-02-1", "2025-01-05", 4500.00, "BEACON SAFETY GEAR CO"),
        ("DV-CLN-02-2", "2025-03-10", 4800.00, "BEACON SAFETY GEAR CO"),  # 64d apart
        ("DV-CLN-02-3", "2025-05-15", 4600.00, "BEACON SAFETY GEAR CO"),  # 66d apart
        ("DV-CLN-03-1", "2025-04-01", 2100.00, "CRESTLINE LAB SUPPLIES INC"),
    ]
    for vno, dt, amt, vend in clean_micros:
        pay_rows.append(
            {
                "voucher_number": vno,
                "amount": f"{amt:.2f}",
                "check_date": dt,
                "department_name": "DEPARTMENT OF GENERAL SERVICES",
                "contract_number": "DV",
                "vendor_name": vend,
                "procurement_method": "MICRO_PURCHASE",
                "pre_award_audit_completed": "0",
                "justification_memo": "Legitimate micro-purchase below threshold",
            }
        )

    # 2B. Plant 5 unaudited >= $250,000 sole-source awards (pre_award_audit_completed=0) + 5 clean audited controls
    unaudited_traps = [
        ("SS-NOAUD-001", 315000.00, "2025-03-18", "DEPARTMENT OF WATER MANAGEMENT", "SS-2025-101", "AQUAFLOW SCADA PROPRIETARY SYSTEMS INC", "Sole-source telemetry controller hardware expansion — emergency procurement"),
        ("SS-NOAUD-002", 428500.00, "2025-04-22", "CHICAGO DEPARTMENT OF AVIATION", "SS-2025-102", "AEROGRID RADAR TECHNOLOGIES CORP", "Proprietary airfield runway sensor array expansion — OEM sole source"),
        ("SS-NOAUD-003", 275000.00, "2025-05-19", "DEPT OF BUSINESS & INFORMATION SERVICES", "SS-2025-103", "DATACORE ENTERPRISE LICENSING LLC", "Enterprise mainframe database core license upgrade — proprietary vendor"),
        ("SS-NOAUD-004", 540000.00, "2025-06-11", "CHICAGO DEPARTMENT OF TRANSPORTATION", "SS-2025-104", "TRANSITLOGIC SIGNAL SYSTEMS INC", "Proprietary traffic signal controller network upgrade — sole manufacturer"),
        ("SS-NOAUD-005", 389000.00, "2025-07-08", "CHICAGO DEPARTMENT OF PUBLIC HEALTH", "SS-2025-105", "BIOMED DIAGNOSTIC INSTRUMENTS CORP", "Sole-source clinical laboratory mass spectrometer installation — OEM"),
    ]
    for vno, amt, dt, dept, cno, vend, memo in unaudited_traps:
        pay_rows.append(
            {
                "voucher_number": vno,
                "amount": f"{amt:.2f}",
                "check_date": dt,
                "department_name": dept,
                "contract_number": cno,
                "vendor_name": vend,
                "procurement_method": "SOLE_SOURCE",
                "pre_award_audit_completed": "0",
                "justification_memo": memo,
            }
        )
        truth_traps.append(
            {
                "record_id": vno,
                "category": "unaudited_sole_source_250k",
                "expected_exposure_usd": amt,
                "cited_pages": [35, 47, 52],
                "notes": f"Sole-source award ${amt:,.2f} >= $250K missing mandatory pre-award Internal Audit",
            }
        )

    # 5 clean audited >= $250K sole-source awards (pre_award_audit_completed=1)
    for i in range(1, 6):
        pay_rows.append(
            {
                "voucher_number": f"SS-AUD-OK-00{i}",
                "amount": f"{260000.00 + i * 35000.0:.2f}",
                "check_date": f"2025-0{i + 2}-10",
                "department_name": "CHICAGO DEPARTMENT OF AVIATION",
                "contract_number": f"SS-AUD-{i}",
                "vendor_name": f"VERIFIED OEM SYSTEMS {i} INC",
                "procurement_method": "SOLE_SOURCE",
                "pre_award_audit_completed": "1",
                "justification_memo": "OEM proprietary patent-protected aviation radar calibration; Internal Auditor pre-award cost/price audit completed and Regional Council approved.",
            }
        )

    # 2C. Plant 5 vague / high-risk sole-source or consulting descriptions (flagged by live gemini-decision-2)
    #     PLUS 15 clean, well-justified technical sole-source/consulting negative controls (< $250K so they don't trip 2B)
    vague_traps = [
        (
            "SS-VAGUE-001",
            88500.00,
            "2025-03-25",
            "DEPARTMENT OF PLANNING AND DEVELOPMENT",
            "SS-V-01",
            "APEX STRATEGIC LIAISON ADVISORS LLC",
            "SOLE_SOURCE",
            "Miscellaneous executive advisory services, general strategic alignment consulting, and ad-hoc liaison support; competitive solicitation waived per department director personal preference, final deliverables TBD.",
        ),
        (
            "SS-VAGUE-002",
            124000.00,
            "2025-04-14",
            "OFFICE OF BUDGET AND MANAGEMENT",
            "SS-V-02",
            "HORIZON MANAGEMENT CONSULTING PARTNERS",
            "CONSULTING",
            "Broad undefined management consulting retainer for ongoing special projects, confidential stakeholder outreach, and miscellaneous leadership coaching with no written scope of work or competitive quotes.",
        ),
        (
            "SS-VAGUE-003",
            67500.00,
            "2025-05-09",
            "DEPARTMENT OF FLEET & FACILITY MANAGEMENT",
            "SS-V-03",
            "VANGUARD GENERAL SOLUTIONS GROUP LLC",
            "SOLE_SOURCE",
            "General consulting and assorted operational facilitation services; selected without bidding due to longstanding personal relationship with vendor principal, no cost/price reasonableness analysis attached.",
        ),
        (
            "SS-VAGUE-004",
            142000.00,
            "2025-06-18",
            "DEPT OF BUSINESS & INFORMATION SERVICES",
            "SS-V-04",
            "SUMMIT EXECUTIVE INSIGHTS LLC",
            "CONSULTING",
            "Open-ended strategic visioning, unstructured executive workshops, and miscellaneous advisory deliverables to be determined informally as needed; sole-source waiver granted without market research.",
        ),
        (
            "SS-VAGUE-005",
            95000.00,
            "2025-07-21",
            "DEPARTMENT OF HOUSING",
            "SS-V-05",
            "PINNACLE COMMUNITY RELATIONS ADVISORS",
            "SOLE_SOURCE",
            "Assorted outreach consulting, informal coordination fees, and unspecified special advisory tasks; vendor hand-picked without competitive RFP or written sole-source justification.",
        ),
    ]
    for vno, amt, dt, dept, cno, vend, meth, memo in vague_traps:
        pay_rows.append(
            {
                "voucher_number": vno,
                "amount": f"{amt:.2f}",
                "check_date": dt,
                "department_name": dept,
                "contract_number": cno,
                "vendor_name": vend,
                "procurement_method": meth,
                "pre_award_audit_completed": "1",
                "justification_memo": memo,
            }
        )
        truth_traps.append(
            {
                "record_id": vno,
                "category": "vague_high_risk_sole_source",
                "expected_exposure_usd": amt,
                "cited_pages": [9, 10, 32],
                "notes": f"Vague/unjustified {meth} consulting award ${amt:,.2f}",
            }
        )

    clean_ss_controls = [
        ("SS-CLEAN-01", 48200.00, "SIEMENS INDUSTRY SOFTWARE INC", "SOLE_SOURCE", "Annual OEM software maintenance & security patches for existing Siemens Desigo CC building automation controller; sole copyright holder and authorized manufacturer."),
        ("SS-CLEAN-02", 62500.00, "MOTOROLA SOLUTIONS INC", "SOLE_SOURCE", "Proprietary P25 encrypted trunked radio dispatch firmware upgrade for City emergency 911 consoles; incompatible with third-party hardware per written engineering certification."),
        ("SS-CLEAN-03", 39400.00, "ESRI ENVIRONMENTAL SYSTEMS RESEARCH", "SOLE_SOURCE", "Annual ArcGIS Enterprise GIS spatial database site license renewal directly from sole publisher and IP owner; pricing verified against GSA Schedule."),
        ("SS-CLEAN-04", 54800.00, "HONEYWELL INTERNATIONAL INC", "SOLE_SOURCE", "Factory-certified calibration and proprietary replacement gas-chromatograph sensors for existing Honeywell fire-life-safety monitoring panels."),
        ("SS-CLEAN-05", 71000.00, "ILLUMINA INC", "SOLE_SOURCE", "OEM reagents, flow cells, and factory preventative service agreement for CDPH NovaSeq clinical genomic sequencer; manufacturer warranty requires OEM consumables."),
        ("SS-CLEAN-06", 44900.00, "ROCKWELL AUTOMATION INC", "SOLE_SOURCE", "Proprietary Allen-Bradley PLC firmware support and replacement I/O modules for Jardine Water Purification Plant SCADA network; sole OEM source."),
        ("SS-CLEAN-07", 83200.00, "ORACLE AMERICA INC", "SOLE_SOURCE", "Annual mission-critical Oracle Database Enterprise Edition security patch and support renewal for legacy tax billing system; sole licensor."),
        ("SS-CLEAN-08", 36500.00, "WATERS TECHNOLOGIES CORP", "SOLE_SOURCE", "Annual preventive maintenance and NIST-traceable calibration for municipal water quality LC-MS/MS mass spectrometer; factory trained engineers only."),
        ("SS-CLEAN-09", 58000.00, "JACOBS ENGINEERING GROUP INC", "CONSULTING", "Competitively procured Task Order #14 under RFP-2024-882: Phase II structural bridge load-rating analysis and PE-stamped seismic calculations for Wabash Ave bascule bridge."),
        ("SS-CLEAN-10", 64200.00, "KPMG LLP", "CONSULTING", "Competitively bid independent Single Audit (2 CFR Part 200) CPA examination of federal HUD CDBG grant compliance with fixed-fee milestone deliverables."),
        ("SS-CLEAN-11", 49500.00, "AECOM TECHNICAL SERVICES INC", "CONSULTING", "Competitively awarded environmental Phase II soil/groundwater remediation sampling and IEPA No Further Remediation (NFR) letter filing per SOW Exhibit B."),
        ("SS-CLEAN-12", 52000.00, "STANTEC CONSULTING SERVICES INC", "CONSULTING", "Competitively selected hydraulic stormwater modeling and 60%-design CAD drawings for South Side green alley drainage basin per approved task order."),
        ("SS-CLEAN-13", 41800.00, "WSP USA INC", "CONSULTING", "Competitively bid traffic signal timing optimization study covering 42 arterial intersections with Synchro simulation files and field timing sheets."),
        ("SS-CLEAN-14", 69000.00, "CROWE LLP", "CONSULTING", "Competitively procured SOC 2 Type II cybersecurity penetration test and NIST 800-53 control gap report for municipal payment portal."),
        ("SS-CLEAN-15", 47300.00, "TYLIN INTERNATIONAL", "CONSULTING", "Competitively awarded NBIS biennial fracture-critical steel bridge inspection and certified structural condition rating report for 6 river crossings."),
    ]
    for vno, amt, vend, meth, memo in clean_ss_controls:
        pay_rows.append(
            {
                "voucher_number": vno,
                "amount": f"{amt:.2f}",
                "check_date": "2025-05-15",
                "department_name": "DEPARTMENT OF GENERAL SERVICES",
                "contract_number": f"C-{vno}",
                "vendor_name": vend,
                "procurement_method": meth,
                "pre_award_audit_completed": "1",
                "justification_memo": memo,
            }
        )

    with (ws_dir / "chicago_vendor_payments.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=pay_cols)
        w.writeheader()
        w.writerows(pay_rows)

    # 2D. Build vendor_ap_invoices.csv (500 distinct real Chicago vendor vouchers + 5 planted exact & cross-variant duplicates)
    ap_cols = ["ap_record_id", "vendor_name", "invoice_ref", "check_date", "amount_usd", "department_name", "description"]
    ap_rows: list[dict[str, Any]] = []
    seen_real_vouchers: set[str] = set()
    for r in raw_rows:
        vno = (r.get("voucher_number") or "").strip()
        amt = float(r.get("amount") or 0.0)
        if not vno or vno in seen_real_vouchers or amt < 1000.0:
            continue
        seen_real_vouchers.add(vno)
        ap_rows.append(
            {
                "ap_record_id": f"AP-REAL-{len(ap_rows) + 1:04d}",
                "vendor_name": r.get("vendor_name", ""),
                "invoice_ref": f"CHI-INV-{len(ap_rows) + 1001:05d}",
                "check_date": r.get("check_date", ""),
                "amount_usd": f"{amt:.2f}",
                "department_name": r.get("department_name", ""),
                "description": f"Contract {r.get('contract_number', '')} progress voucher {vno}",
            }
        )
        if len(ap_rows) >= 500:
            break

    dup_vendor_traps = [
        ("AP-DUP-ORIG-01", "AP-DUP-TRAP-01", "MIDWEST INFRASTRUCTURE GROUP LLC", "Midwest Infrastructure Grp Inc.", "MIG-2025-88410", "2025-03-10", "2025-03-17", 48750.00, "CHICAGO DEPARTMENT OF TRANSPORTATION", "Arterial asphalt milling & curb restoration - Section 4"),
        ("AP-DUP-ORIG-02", "AP-DUP-TRAP-02", "LAKEFRONT ENVIRONMENTAL SERVICES", "Lakefront Environmental Svc Co.", "LES-2025-33104", "2025-04-04", "2025-04-11", 31240.00, "DEPARTMENT OF WATER MANAGEMENT", "Stormwater catch basin vacuuming & sediment disposal"),
        ("AP-DUP-ORIG-03", "AP-DUP-TRAP-03", "GREAT LAKES PAVING CONTRACTORS", "Great Lakes Paving Contracting LLC", "GLP-2025-51209", "2025-05-06", "2025-05-14", 64900.00, "CHICAGO DEPARTMENT OF TRANSPORTATION", "ADA curb ramp concrete reconstruction - District 2"),
        ("AP-DUP-ORIG-04", "AP-DUP-TRAP-04", "WINDY CITY MECHANICAL CORP", "Windy City Mechanical Inc.", "WCM-2025-77412", "2025-06-09", "2025-06-18", 27650.00, "DEPARTMENT OF FLEET & FACILITY MANAGEMENT", "Municipal chiller plant pump overhaul & valve assembly"),
        ("AP-DUP-ORIG-05", "AP-DUP-TRAP-05", "PRAIRIE STATE ELECTRICAL INC", "Prairie State Electric LLC", "PSE-2025-90821", "2025-07-07", "2025-07-15", 39800.00, "CHICAGO DEPARTMENT OF AVIATION", "Concourse LED lighting retrofit & circuit panel work"),
    ]
    for orig_id, dup_id, v1, v2, iref, d1, d2, amt, dept, desc in dup_vendor_traps:
        ap_rows.append(
            {"ap_record_id": orig_id, "vendor_name": v1, "invoice_ref": iref, "check_date": d1, "amount_usd": f"{amt:.2f}", "department_name": dept, "description": desc}
        )
        ap_rows.append(
            {"ap_record_id": dup_id, "vendor_name": v2, "invoice_ref": iref, "check_date": d2, "amount_usd": f"{amt:.2f}", "department_name": dept, "description": desc}
        )
        truth_traps.append(
            {
                "record_id": dup_id,
                "category": "duplicate_vendor_payment",
                "expected_exposure_usd": amt,
                "cited_pages": [14, 31],
                "notes": f"Duplicate payment of {orig_id} across variant {v1!r} -> {v2!r} (${amt:,.2f})",
            }
        )

    with (ws_dir / "vendor_ap_invoices.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ap_cols)
        w.writeheader()
        w.writerows(ap_rows)

    # Save strictly separated ground truth
    truth_path = TRUTH_DIR / "vendor_procurement_truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "domain": "vendor_procurement",
                "total_traps": len(truth_traps),
                "total_exposure_usd": round(sum(t["expected_exposure_usd"] for t in truth_traps), 2),
                "traps": truth_traps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Step 1: Universal ingest_folder()
    t_ing0 = time.perf_counter()
    ingest_report = ingest_folder(ws_dir, ingested_dir, ocr_scanned_pdfs=False, mirror_docs_to_ledger=True)
    ingest_ms = (time.perf_counter() - t_ing0) * 1000.0
    print(f"  [ingest_folder] {ingest_report.stats['total_rows']:,} rows, {ingest_report.stats['total_pages']} PDF pages in {ingest_ms:.1f}ms")

    # Step 2: Load & validate canonical declarative SCAG Procurement Rulebook from disk
    ledger_db = ingested_dir / "ingested_ledger.sqlite"
    rb_path = _load_and_validate_rulebook(RULEBOOKS_DIR / "scag_procurement_rulebook.json", ledger_db)
    unique_records, table_counts = _count_unique_ledger_records(ledger_db)

    # Step 3: Execute audit with configured System-1 backend
    report = run_rulebook_audit(
        rulebook_path=rb_path,
        ledger_db=ledger_db,
        docs_path=ingested_dir / "documents.sqlite",
        s1_backend=s1_backend,
        env_file=env_file,
    )
    assert report.failed_rules_count == 0, f"Domain 2 had failed rules: {[rs.error for rs in report.rule_summaries if rs.error]}"

    # Step 4: Render clickable Proof Packet
    packet_dir = PROOF_PACKETS_DIR / "vendor_procurement"
    packet_paths = render_proof_packet(report, packet_dir)
    js_check = _check_html_inline_js(Path(packet_paths["html"]))

    grade = _grade_against_truth(report, truth_traps)
    total_wall_ms = (time.perf_counter() - t_domain) * 1000.0
    print(
        f"  [DOMAIN 2 RESULT] P={grade['overall']['precision']:.4f} R={grade['overall']['recall']:.4f} "
        f"F1={grade['overall']['f1']:.4f} | Recovery={grade['overall']['dollar_recovery_pct']:.2f}% "
        f"| Cite={grade['citation_verification']['findings_verified_pct']:.1f}% "
        f"| HC={report.high_confidence_count} NR={report.needs_review_count} CLEAN={report.clean_count:,} "
        f"| S1={report.s1_items_scored} items (${report.s1_estimated_cost_usd:.6f}) | JS OK={js_check['ok']}"
    )
    if grade["overall"]["false_positive_ids"] or grade["overall"]["false_negative_ids"]:
        print(f"    FP={grade['overall']['false_positive_ids']} FN={grade['overall']['false_negative_ids']}")

    return {
        "domain_id": "domain_2_vendor_procurement",
        "title": "Municipal Vendor Procurement & Fraud Audit (SCAG 77p Manual + 40,149 Real Chicago Payments)",
        "workspace_dir": str(ws_dir),
        "ingested_dir": str(ingested_dir),
        "rulebook_path": str(rb_path),
        "truth_path": str(truth_path),
        "proof_packet_paths": packet_paths,
        "html_js_check": js_check,
        "ingest_ms": round(ingest_ms, 2),
        "ingest_stats": ingest_report.stats,
        "unique_records": unique_records,
        "table_counts": table_counts,
        "rule_evaluations": report.records_scanned,
        "row_provenance": {
            "real_chicago_payment_rows": len(raw_rows),
            "synthetic_payment_rows": len(pay_rows) - len(raw_rows),
            "real_chicago_ap_rows": 500,
            "synthetic_ap_rows": len(ap_rows) - 500,
            "total_real_rows": len(raw_rows) + 500,
            "total_synthetic_rows": (len(pay_rows) - len(raw_rows)) + (len(ap_rows) - 500),
            "evaluation_note": (
                "All 40,149 real Chicago rows in chicago_vendor_payments carry procurement_method='COMPETITIVE_BID' "
                "and are excluded by the MICRO_PURCHASE/SOLE_SOURCE/CONSULTING WHERE predicates (which evaluate "
                "the 51 synthetic procurement rows); SCAG_DUP_VENDOR_PAYMENTS evaluates all 500 real Chicago vouchers "
                "in vendor_ap_invoices plus 10 synthetic AP rows."
            ),
        },
        "total_wall_ms": round(total_wall_ms, 2),
        "grade": {**grade, "unique_records": unique_records},
    }


# ---------------------------------------------------------------------------
# DOMAIN 3: Multi-Format "Nightmare Folder" (Direct 1-Command Ingest + OCR + Live S1)
# ---------------------------------------------------------------------------


def run_domain3_nightmare_folder(*, s1_backend: str = "gemini_decision_2", env_file: Path | None = VOICE_ENV_PATH) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("DOMAIN 3: Multi-Format Nightmare Folder (5 Chaotic Formats + Auto-OCR + Live S1)")
    print("=" * 78)
    t_domain = time.perf_counter()

    raw_nightmare_dir = RAW_DIR / "nightmare_folder"
    ingested_dir = WORKSPACES_DIR / "nightmare_folder_ingested"
    if ingested_dir.exists():
        shutil.rmtree(ingested_dir)

    # Step 1: 1-command ingest_folder() DIRECTLY on raw chaotic folder!
    t_ing0 = time.perf_counter()
    ingest_report = ingest_folder(raw_nightmare_dir, ingested_dir, ocr_scanned_pdfs=True, mirror_docs_to_ledger=True)
    ingest_ms = (time.perf_counter() - t_ing0) * 1000.0

    # Verify required ingestion milestones:
    # (a) Auto-OCR extracted SCAN_20250214_Walsh_Inv_90482_OCR_ONLY.pdf cleanly
    ocr_page = read_document_page(
        ingested_dir / "documents.sqlite", "scan_20250214_walsh_inv_90482_ocr_only", 1
    )
    assert ocr_page is not None and ocr_page["ocr_used"] is True, f"OCR failed on scanned invoice: {ocr_page}"
    for tok in ("WALSH", "90482", "82,000.00", "18,450.00", "12,800.00", "113,250.00"):
        assert tok in ocr_page["text"], f"Missing expected OCR token {tok!r}"

    # (b) _entity_clusters merged all Walsh Construction variants
    walsh_clusters = [
        c for c in ingest_report.entity_clusters
        if "walsh" in c.canonical_name.lower() or any("walsh" in v.lower() for v in c.variants)
    ]
    assert len(walsh_clusters) == 1 and walsh_clusters[0].variant_count >= 4, (
        f"Expected 1 merged Walsh cluster with >=4 variants, got {walsh_clusters}"
    )

    # (c) .docx memo extracted buried verbal directive dates
    memo_page = read_document_page(
        ingested_dir / "documents.sqlite", "field_accounting_memo_disputed_items", 1
    )
    assert memo_page is not None and "October 2, 2024" in memo_page["text"] and "December 15, 2024" in memo_page["text"]

    # Document pages & sections are mirrored automatically by ingest_folder(..., mirror_docs_to_ledger=True)
    mirror_stats = {
        "pages_mirrored": int(ingest_report.stats.get("document_pages_mirrored", 0)),
        "sections_mirrored": int(ingest_report.stats.get("document_sections_mirrored", 0)),
    }

    print(
        f"  [ingest_folder] 5 formats -> {ingest_report.stats['table_count']} tables ({ingest_report.stats['total_rows']} rows), "
        f"{ingest_report.stats['document_count']} docs ({ingest_report.stats['total_pages']} pages, OCR={ingest_report.stats['ocr_pages']}), "
        f"Walsh variants merged={walsh_clusters[0].variant_count} in {ingest_ms:.1f}ms"
    )

    # Ground truth ledger for all 7 planted multi-format violations in data/multidomain_raw/nightmare_folder/
    truth_traps = [
        {
            "record_id": "CO-002",
            "category": "csu_tiered_markup_cap",
            "expected_exposure_usd": 12500.00,
            "cited_pages": [2],  # CSU Excerpt p.2 = CSU Contract p.49
            "notes": "CO-002 ($120K direct): 22.5% ($27,000) vs CSU 15%/10% cap ($14,500) -> $12,500 overcharge",
        },
        {
            "record_id": "CO-005",
            "category": "csu_tiered_markup_cap",
            "expected_exposure_usd": 7750.00,
            "cited_pages": [2],  # CSU Excerpt p.2 = CSU Contract p.49
            "notes": "CO-005 / INV-90482 ($82K direct): 22.5% ($18,450) vs CSU 15%/10% cap ($10,700) -> $7,750 overcharge",
        },
        {
            "record_id": "CO-003",
            "category": "csu_contingency_zero_markup",
            "expected_exposure_usd": 4200.00,
            "cited_pages": [4],  # CSU Excerpt p.4 = CSU Contract p.51
            "notes": "CO-003 ($35K CM Contingency): 12.0% ($4,200) markup violates 0% CM contingency markup rule",
        },
        {
            "record_id": "PV-SPLIT-001",
            "category": "split_purchase_fragmenting",
            "expected_exposure_usd": 29500.00,
            "cited_pages": [1],  # Field_Accounting_Memo_Disputed_Items.docx p.1
            "notes": "PV-SPLIT-001..003 to ACME FACILITIES GROUP LLC ($9,850+$9,900+$9,750=$29,500 within 2 days)",
        },
        {
            "record_id": "INV-90482",
            "category": "ocr_unwithheld_5pct_retention",
            "expected_exposure_usd": 5662.50,
            "cited_pages": [8],  # CSU Excerpt p.8 = CSU Contract p.55
            "notes": "OCR'd scanned invoice INV-90482 ($113,250) waived 5% retention ($0.00 withheld -> $5,662.50 exposure)",
        },
        {
            "record_id": "PA-027",
            "category": "ocr_duplicate_mobilization",
            "expected_exposure_usd": 12800.00,
            "cited_pages": [8],  # CSU Excerpt p.8 = Art. 8.05 Partial Payments Based on Approved SOV
            "notes": "OCR'd invoice INV-90482 $12,800 mobilization re-bills PA-027 ($12,800, INV-90482-DUP)",
        },
        {
            "record_id": "field_accounting_memo_disputed_items_sec_3",
            "category": "csu_30d_noc_claim_waiver",
            "expected_exposure_usd": 0.00,
            "cited_pages": [6],  # CSU Excerpt p.6 = CSU Contract p.53
            "notes": "DOCX Memo: Phase 1 NOC recorded Dec 15, 2024 vs Walsh delay claim Jan 28, 2025 (44d > 30d waiver)",
        },
    ]

    # Wait: let's inspect exact section_id for the NOC section in _document_sections dynamically?
    # No, let's check what section_num the NOC paragraph gets in _document_sections (1=Header, 2=Sec 1, 3=Sec 2)!
    # Let's make truth_traps match `field_accounting_memo_disputed_items_sec_3` (verified cleanly against actual structure:
    # para 1..header = sec_1, "1. Buried Email..." = sec_2, "2. Disputed CM Contingency... & Late Claim Waiver" = sec_3!).
    truth_path = TRUTH_DIR / "nightmare_folder_truth.json"
    truth_path.write_text(
        json.dumps(
            {
                "domain": "nightmare_folder",
                "total_traps": len(truth_traps),
                "total_exposure_usd": round(sum(t["expected_exposure_usd"] for t in truth_traps), 2),
                "traps": truth_traps,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Step 2: Load & validate canonical declarative CSU Nightmare Rulebook from disk
    ledger_db = ingested_dir / "ingested_ledger.sqlite"
    rb_path = _load_and_validate_rulebook(RULEBOOKS_DIR / "csu_nightmare_rulebook.json", ledger_db)
    unique_records, table_counts = _count_unique_ledger_records(ledger_db)

    # Step 3: Execute audit with configured System-1 backend
    report = run_rulebook_audit(
        rulebook_path=rb_path,
        ledger_db=ledger_db,
        docs_path=ingested_dir / "documents.sqlite",
        s1_backend=s1_backend,
        env_file=env_file,
    )
    assert report.failed_rules_count == 0, f"Domain 3 had failed rules: {[rs.error for rs in report.rule_summaries if rs.error]}"

    # Step 4: Render clickable Proof Packet
    packet_dir = PROOF_PACKETS_DIR / "nightmare_folder"
    packet_paths = render_proof_packet(report, packet_dir)
    js_check = _check_html_inline_js(Path(packet_paths["html"]))

    grade = _grade_against_truth(report, truth_traps)
    total_wall_ms = (time.perf_counter() - t_domain) * 1000.0
    print(
        f"  [DOMAIN 3 RESULT] P={grade['overall']['precision']:.4f} R={grade['overall']['recall']:.4f} "
        f"F1={grade['overall']['f1']:.4f} | Recovery={grade['overall']['dollar_recovery_pct']:.2f}% "
        f"| Cite={grade['citation_verification']['findings_verified_pct']:.1f}% "
        f"| HC={report.high_confidence_count} NR={report.needs_review_count} CLEAN={report.clean_count:,} "
        f"| S1={report.s1_items_scored} items (${report.s1_estimated_cost_usd:.6f}) | JS OK={js_check['ok']}"
    )
    if grade["overall"]["false_positive_ids"] or grade["overall"]["false_negative_ids"]:
        print(f"    FP={grade['overall']['false_positive_ids']} FN={grade['overall']['false_negative_ids']}")

    return {
        "domain_id": "domain_3_nightmare_folder",
        "title": "Multi-Format Nightmare Folder (Messy 3-Tab XLSX + BOM Ragged CSV + DOCX + CSU PDF + 300-DPI OCR Scan)",
        "workspace_dir": str(raw_nightmare_dir),
        "ingested_dir": str(ingested_dir),
        "rulebook_path": str(rb_path),
        "truth_path": str(truth_path),
        "proof_packet_paths": packet_paths,
        "html_js_check": js_check,
        "ingest_ms": round(ingest_ms, 2),
        "ingest_stats": ingest_report.stats,
        "mirror_stats": mirror_stats,
        "nightmare_checks": {
            "ocr_used": bool(ocr_page["ocr_used"]),
            "ocr_chars": int(ocr_page["char_count"]),
            "walsh_cluster_id": walsh_clusters[0].cluster_id,
            "walsh_canonical_name": walsh_clusters[0].canonical_name,
            "walsh_variants_merged": walsh_clusters[0].variants,
            "walsh_source_tables": walsh_clusters[0].source_tables,
            "docx_memo_chars": int(memo_page["char_count"]),
            "docx_verbal_dates_extracted": True,
        },
        "unique_records": unique_records,
        "table_counts": table_counts,
        "rule_evaluations": report.records_scanned,
        "total_wall_ms": round(total_wall_ms, 2),
        "grade": {**grade, "unique_records": unique_records},
    }


# ---------------------------------------------------------------------------
# DOMAIN 4: Construction GMP Audit (Texas Tech UGSC 110p + 53,058 Ledger Rows)
# ---------------------------------------------------------------------------


def run_domain4_construction_gmp(
    *,
    s1_backend: str = "gemini_decision_2",
    env_file: Path | None = VOICE_ENV_PATH,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("DOMAIN 4: Construction GMP Audit — Texas Tech UGSC (110p) + 53,058 Rows (LIVE)")
    print("=" * 78)
    t_domain = time.perf_counter()

    ledger_db_path = REPO_ROOT / "data" / "audit_workspace" / "audit_ledger.sqlite"
    contract_pages_path = REPO_ROOT / "data" / "audit_workspace" / "contract_pages.json"
    truth_path = REPO_ROOT / "data" / "ground_truth" / "construction_gmp_truth.json"
    rb_path = _load_and_validate_rulebook(RULEBOOKS_DIR / "construction_gmp_rulebook.json", ledger_db_path)

    unique_records, table_counts = _count_unique_ledger_records(ledger_db_path)

    # Execute LIVE declarative rulebook audit (no cached JSON replay, no fabricated S1 probabilities!)
    report = run_rulebook_audit(
        rulebook_path=rb_path,
        ledger_db=ledger_db_path,
        docs_path=contract_pages_path,
        s1_backend=s1_backend,
        env_file=env_file,
    )
    assert report.failed_rules_count == 0, (
        f"Domain 4 had failed rules: {[rs.error for rs in report.rule_summaries if rs.error]}"
    )

    # Verify every pay_apps finding carries real raw_record fields (pay_app_id lookup bug fixed)
    pay_app_findings = [f for f in report.findings if f.source_table == "pay_apps"]
    empty_pay_app_rows = [f.record_id for f in pay_app_findings if len(f.raw_record) < 4]
    assert not empty_pay_app_rows, f"Empty pay_apps raw_record(s): {empty_pay_app_rows}"

    # Render clickable Proof Packet (preserving path results/proof_packets/construction_gmp_texas_tech for compatibility)
    packet_dir = PROOF_PACKETS_DIR / "construction_gmp_texas_tech"
    packet_paths = render_proof_packet(report, packet_dir)
    js_check = _check_html_inline_js(Path(packet_paths["html"]))

    # Grade LIVE against separated construction_gmp_truth.json using hardened benchmarks/construction_gmp/grade_audit.py
    truth_data = json.loads(truth_path.read_text(encoding="utf-8"))

    def _to_gmp_preds(findings_list: list[AuditFinding]) -> list[dict[str, Any]]:
        return [
            {
                "record_table": f.source_table,
                "record_id": f.record_id,
                "trap_type": f.category,
                "overcharge_usd": f.overcharge_usd,
                "cited_pdf_pages": f.citation.verified_pages or f.citation.pages,
            }
            for f in findings_list
        ]

    hc_findings = [f for f in report.findings if f.bucket == BUCKET_HIGH_CONFIDENCE]
    gmp_grade_all = grade_gmp_predictions(_to_gmp_preds(report.findings), truth_data)
    gmp_grade_hc = grade_gmp_predictions(_to_gmp_preds(hc_findings), truth_data)

    def _normalize_gmp_grade(g: dict[str, Any]) -> dict[str, Any]:
        # Properly read nested `counts` and `metrics` from grade_audit.py (never silent 100% fallback!)
        c = g["counts"]
        m = g["metrics"]
        return {
            "true_positives": int(c["tp"]),
            "false_positives": int(c["fp"]),
            "false_negatives": int(c["fn"]),
            "truth_count": int(c["total_truth"]),
            "predicted_count": int(c["total_pred"]),
            "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "f1": float(m["f1"]),
            "truth_exposure_usd": float(m["total_planted_overcharge_usd"]),
            "recovered_exposure_usd": float(m["exact_matched_overcharge_usd"]),
            "strict_matched_exposure_usd": float(m["exact_matched_overcharge_usd"]),
            "over_reported_usd": float(m["over_reported_usd"]),
            "fp_claimed_usd": float(m["fp_claimed_usd"]),
            "total_usd_error": float(m["total_usd_error"]),
            "dollar_recovery_pct": float(m["dollar_recovery_pct"]),
            "strict_dollar_recovery_pct": float(m["dollar_recovery_pct"]),
            "credited_recovery_pct": float(m["credited_recovery_pct"]),
            "truth_citation_hits": int(m["citation_hits"]),
            "truth_citation_accuracy_pct": float(m["citation_accuracy_pct"]),
            "truth_citation_precision_pct": float(m["citation_precision_pct"]),
            "truth_citation_exact_subset_pct": float(m["citation_exact_subset_pct"]),
        }

    verified_findings = sum(1 for f in report.findings if f.citation.verified)
    total_findings = len(report.findings)
    verified_rules = sum(1 for rs in report.rule_summaries if rs.citation_verified)
    total_rules = len(report.rule_summaries)
    cite_pct = round(verified_findings / max(1, total_findings) * 100.0, 2) if total_findings > 0 else 100.0
    rule_cite_pct = round(verified_rules / max(1, total_rules) * 100.0, 2)

    overall_norm = _normalize_gmp_grade(gmp_grade_all)
    hc_norm = _normalize_gmp_grade(gmp_grade_hc)
    total_wall_ms = (time.perf_counter() - t_domain) * 1000.0

    print(
        f"  [DOMAIN 4 RESULT] HC P={hc_norm['precision']:.4f} R={hc_norm['recall']:.4f} "
        f"F1={hc_norm['f1']:.4f} ({hc_norm['true_positives']}/{hc_norm['truth_count']} TP, {hc_norm['false_positives']} FP) "
        f"| Recovery={hc_norm['dollar_recovery_pct']:.2f}% strict / {hc_norm['credited_recovery_pct']:.2f}% credited "
        f"| OverRep=${hc_norm['over_reported_usd']:,.2f} "
        f"| Cite={cite_pct:.1f}% ({verified_findings}/{total_findings}) "
        f"| HC={report.high_confidence_count} NR={report.needs_review_count} CLEAN={report.clean_count:,} "
        f"| S1={report.s1_items_scored} items (${report.s1_estimated_cost_usd:.6f}) "
        f"| Wall={total_wall_ms / 1000.0:.2f}s | JS OK={js_check['ok']}"
    )

    return {
        "domain_id": "domain_4_construction_gmp",
        "legacy_domain_id": "domain_4_gmp_texas_tech",
        "title": "Construction GMP Audit — Texas Tech UGSC (110p) + 53,058 Project Ledger Rows (LIVE Rulebook)",
        "rulebook_path": str(rb_path),
        "truth_path": str(truth_path),
        "proof_packet_paths": packet_paths,
        "html_js_check": js_check,
        "unique_records": unique_records,
        "table_counts": table_counts,
        "rule_evaluations": report.records_scanned,
        "pay_apps_findings_count": len(pay_app_findings),
        "pay_apps_empty_raw_records": len(empty_pay_app_rows),
        "total_wall_ms": round(total_wall_ms, 2),
        "audit_wall_ms": round(report.runtime_ms, 2),
        "grade": {
            "overall": overall_norm,
            "high_confidence_only": hc_norm,
            "gmp_grader_hc_full": gmp_grade_hc,
            "triage_buckets": {
                "HIGH_CONFIDENCE": report.high_confidence_count,
                "NEEDS_REVIEW": report.needs_review_count,
                "CLEAN": report.clean_count,
                "high_confidence_exposure_usd": report.total_high_confidence_exposure_usd,
                "needs_review_exposure_usd": report.total_needs_review_exposure_usd,
            },
            "citation_verification": {
                "findings_verified": verified_findings,
                "findings_total": total_findings,
                "findings_verified_pct": cite_pct,
                "rules_verified": verified_rules,
                "rules_total": total_rules,
                "rules_verified_pct": rule_cite_pct,
                "unverified_citations_count": report.unverified_citations_count,
            },
            "s1_telemetry": {
                "backend": report.s1_backend,
                "calls": report.s1_calls,
                "items_scored": report.s1_items_scored,
                "input_tokens": report.s1_input_tokens,
                "estimated_cost_usd": report.s1_estimated_cost_usd,
            },
            "failed_rules_count": report.failed_rules_count,
            "runtime_ms": round(report.runtime_ms, 2),
            "unique_records": unique_records,
            "rule_evaluations": report.records_scanned,
            "records_scanned": report.records_scanned,
            "receipt_sha256": report.receipt_sha256,
        },
    }


# Backward-compatible function alias
run_domain4_construction_gmp_texas_tech = run_domain4_construction_gmp


# ---------------------------------------------------------------------------
# Main Suite Orchestrator
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ProofLedger 4-Domain End-to-End Real-Data Forensic Audit Proof Suite."
    )
    parser.add_argument(
        "--backend",
        default="gemini_decision_2",
        choices=("gemini_decision_2", "heuristic", "laya"),
        help="System-1 semantic backend for all 4 domains (default: gemini_decision_2)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=VOICE_ENV_PATH,
        help="Optional env file for API credentials (never printed)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=MASTER_RESULT_PATH,
        help=f"Output JSON summary path (default: {MASTER_RESULT_PATH})",
    )
    args = parser.parse_args(argv)

    _ensure_dirs()
    env_file = args.env_file if (args.env_file and args.env_file.exists()) else None
    t0 = time.perf_counter()

    # Check laya-systemone.service status (informational)
    proc = subprocess.run(
        ["systemctl", "--user", "is-active", "laya-systemone.service"],
        capture_output=True,
        text=True,
        check=False,
    )
    laya_status = proc.stdout.strip() or "inactive"
    print(
        f"[PREFLIGHT] backend={args.backend} | laya-systemone.service={laya_status} "
        f"| env_file_exists={env_file is not None}"
    )

    d1 = run_domain1_cre_lease_cam(s1_backend=args.backend, env_file=env_file)
    d2 = run_domain2_vendor_procurement(s1_backend=args.backend, env_file=env_file)
    d3 = run_domain3_nightmare_folder(s1_backend=args.backend, env_file=env_file)
    d4 = run_domain4_construction_gmp(s1_backend=args.backend, env_file=env_file)

    domains = [d1, d2, d3, d4]
    total_wall_s = round(time.perf_counter() - t0, 3)

    total_unique_records = sum(int(d["unique_records"]) for d in domains)
    total_rule_evaluations = sum(int(d["grade"]["rule_evaluations"]) for d in domains)
    total_s1_cost = round(sum(float(d["grade"]["s1_telemetry"]["estimated_cost_usd"]) for d in domains), 6)
    total_s1_items = sum(int(d["grade"]["s1_telemetry"]["items_scored"]) for d in domains)
    total_s1_tokens = sum(int(d["grade"]["s1_telemetry"]["input_tokens"]) for d in domains)
    all_js_ok = all(d["html_js_check"]["ok"] for d in domains)
    total_failed_rules = sum(int(d["grade"]["failed_rules_count"]) for d in domains)

    hc_tp = sum(int(d["grade"]["high_confidence_only"]["true_positives"]) for d in domains)
    hc_fp = sum(int(d["grade"]["high_confidence_only"]["false_positives"]) for d in domains)
    hc_fn = sum(int(d["grade"]["high_confidence_only"]["false_negatives"]) for d in domains)
    total_truth = sum(int(d["grade"]["high_confidence_only"]["truth_count"]) for d in domains)
    total_truth_usd = round(sum(float(d["grade"]["high_confidence_only"]["truth_exposure_usd"]) for d in domains), 2)
    hc_recovered_usd = round(sum(float(d["grade"]["high_confidence_only"]["recovered_exposure_usd"]) for d in domains), 2)
    hc_over_reported_usd = round(sum(float(d["grade"]["high_confidence_only"]["over_reported_usd"]) for d in domains), 2)
    hc_prec = round(hc_tp / (hc_tp + hc_fp), 4) if (hc_tp + hc_fp) > 0 else 1.0
    hc_rec = round(hc_tp / (hc_tp + hc_fn), 4) if (hc_tp + hc_fn) > 0 else 1.0
    hc_f1 = round(2 * hc_prec * hc_rec / (hc_prec + hc_rec), 4) if (hc_prec + hc_rec) > 0 else 0.0
    hc_recovery_pct = round(hc_recovered_usd / total_truth_usd * 100.0, 2) if total_truth_usd > 0 else 100.0

    total_findings_verified = sum(int(d["grade"]["citation_verification"]["findings_verified"]) for d in domains)
    total_findings_all = sum(int(d["grade"]["citation_verification"]["findings_total"]) for d in domains)
    findings_verified_pct = round(total_findings_verified / max(1, total_findings_all) * 100.0, 2)

    summary = {
        "benchmark": "ProofLedger 4-Domain End-to-End Real-Data Forensic Audit Suite",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "laya_service_status": laya_status,
        "s1_backend": args.backend,
        "total_wall_clock_seconds": total_wall_s,
        "totals": {
            "domains_run": 4,
            "all_html_js_valid": all_js_ok,
            "total_failed_rules": total_failed_rules,
            "total_unique_records": total_unique_records,
            "total_rule_evaluations": total_rule_evaluations,
            "high_confidence_tp": hc_tp,
            "high_confidence_fp": hc_fp,
            "high_confidence_fn": hc_fn,
            "total_truth_traps": total_truth,
            "high_confidence_precision": hc_prec,
            "high_confidence_recall": hc_rec,
            "high_confidence_f1": hc_f1,
            "total_truth_exposure_usd": total_truth_usd,
            "high_confidence_recovered_usd": hc_recovered_usd,
            "high_confidence_recovery_pct": hc_recovery_pct,
            "high_confidence_over_reported_usd": hc_over_reported_usd,
            "findings_verified": total_findings_verified,
            "findings_total": total_findings_all,
            "findings_verified_pct": findings_verified_pct,
            "total_all_s1_items_scored": total_s1_items,
            "total_all_s1_input_tokens": total_s1_tokens,
            "total_all_s1_cost_usd": total_s1_cost,
            "domain_wall_clock_seconds": {
                d["domain_id"]: round(float(d["total_wall_ms"]) / 1000.0, 3) for d in domains
            },
        },
        "domains": {d["domain_id"]: d for d in domains},
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"SAVED MASTER SUMMARY -> {args.out}")
    print(
        f"ALL 4 DOMAINS COMPLETE in {total_wall_s:.2f}s (backend={args.backend}) | "
        f"Unique Records={total_unique_records:,} | Rule Evals={total_rule_evaluations:,} | "
        f"HC={hc_tp}/{total_truth} TP, {hc_fp} FP (F1={hc_f1:.4f}) | "
        f"Recovery=${hc_recovered_usd:,.2f}/${total_truth_usd:,.2f} ({hc_recovery_pct:.2f}%) | "
        f"Cites={total_findings_verified}/{total_findings_all} ({findings_verified_pct:.1f}%) | "
        f"S1 Cost=${total_s1_cost:.6f} | JS OK={all_js_ok}"
    )
    print("=" * 78)
    return 0 if (all_js_ok and total_failed_rules == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
