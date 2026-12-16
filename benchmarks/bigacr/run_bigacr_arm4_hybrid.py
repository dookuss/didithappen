#!/usr/bin/env python3
"""BigACR Arm 4 — Hybrid Production Mode Forensic Construction Audit Engine.

Architecture:
  1. System-2 Planner + 1-Tool Code Mode (deterministic SQL/Python for all
     arithmetic, tiered markup caps, 0% CMAR GMP rule, notice deadlines
     cross-referenced against daily_site_logs, allowance/buyout rules,
     AIA G702/G703 Pay App math, retainage & stored-materials caps, and
     exact/near-duplicate invoice detection).
  2. O(log N) Contract Page Index (`src/harness/tree_memory.py` `TreeMemory`)
     over `contract_pages.json` to locate and verbatim-verify governing
     1-indexed PDF page citations and numeric contractual thresholds.
  3. Live Local CUDA System-1 (`src/harness/system1.py` Laya `:8797`,
     `model="english"`) for batched semantic triage of General Conditions
     creep (`gc_creep`) buried inside direct trade cost codes (Divs 02-33).

Runtime cost: $0.00 (100% local SQLite + Python + CUDA Laya).
"""

from __future__ import annotations

import argparse
from datetime import date
import json
import math
from pathlib import Path
import re
import sqlite3
import sys
import time
from typing import Any

# Ensure `src/` is importable when run from repo root or anywhere else
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from harness.system1 import LayaBackend, System1Client
from harness.tree_memory import TreeMemory


# ---------------------------------------------------------------------------
# 1. Contract Rule & Exact 1-Indexed Page Verification via TreeMemory
# ---------------------------------------------------------------------------


def discover_contract_citations(contract_pages_path: Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Index contract_pages.json with TreeMemory and verify exact 1-indexed pages."""
    tm = TreeMemory(":memory:")
    index_stats = tm.index_pages_json(contract_pages_path)

    # Locate exact 1-indexed pages for each governing clause using TreeMemory search + verbatim read_page verification
    clause_specs: dict[str, tuple[str, str]] = {
        "allowance_def": ("1.3 Allowance unused Allowance Owner's Contingency Buyout Contingency", r"1\.3\s+Allowance"),
        "app_for_payment_def": ("1.6 Application for Payment invoice has not been submitted", r"1\.6\s+Application\s+for\s+Payment"),
        "cm_contingency_def": ("1.25 Contractor's Contingency Construction Phase fee", r"1\.25\s+Contractor"),
        "sov_gc_separate": ("10.1.1.1 Work items general conditions separate line items", r"10\.1\.1\.1"),
        "progress_payments": ("10.2 Progress Payments execute the Change Order", r"10\.2\s+Progress\s+Payments"),
        "stored_materials_85": ("10.3.1 Payment for stored materials eighty-five 85 percent", r"10\.3\.1"),
        "retainage_5_65_surety": ("10.3.2 Retainage five 5 percent sixty-five 65 percent surety", r"10\.3\.2\s+Retainage"),
        "sub_retainage_parity": ("10.3.2.3 Contractor shall not withhold retainage Subcontractors greater", r"10\.3\.2\.3"),
        "ccp_objection_15d": ("11.1.3.1 written objection within fifteen 15 days CCP approval", r"11\.1\.3\.1"),
        "gmp_buyout_process": ("11.1.4 GMP Buyout Process Buyout Contingency Owner's Contingency", r"11\.1\.4"),
        "owner_ccr_21d": ("11.1.5.2 twenty-one 21 days receipt Owner's CCR submit CCP", r"11\.1\.5\.2"),
        "use_of_allowances": ("11.1.5.5 Use of Allowances deficit CM Contingency Owner's Contingency", r"11\.1\.5\.5"),
        "no_verbal_order": ("11.1.6 No verbal order verbal statement verbal direction", r"11\.1\.6"),
        "ccr_response_21d": ("11.7.2 written response change request CCR twenty-one 21 days", r"11\.7\.2"),
        "verbal_emergency_24h": ("11.7.3 unexpected circumstance verbal written confirmation twenty-four 24 hours", r"11\.7\.3"),
        "tiered_markup_caps": ("11.8 Pricing Change Order Work fifteen 15 percent first $10,000 net addition", r"11\.8\.1\.1"),
        "cmar_gmp_zero_markup": ("11.8.4 Guaranteed Maximum Price Construction Manager-at-Risk NOT entitled mark-up", r"11\.8\.4"),
        "audit_records": ("16.4 Administrative Inspections and Audits records", r"16\.4"),
    }

    verified_pages: dict[str, int] = {}
    pages_read = 0
    for key, (fts_query, verify_regex) in clause_specs.items():
        hits = tm.search_contract(fts_query, limit=6)
        rx = re.compile(verify_regex, re.IGNORECASE)
        found_page: int | None = None
        for h in hits:
            pnum = int(h["page_number"])
            pg = tm.read_page(pnum)
            pages_read += 1
            if pg.get("ok") and rx.search(pg.get("text", "")):
                found_page = pnum
                break
        if found_page is None:
            # Fallback full scan through TreeMemory's indexed pages table (still lossless)
            for pnum in range(1, int(index_stats["page_count"]) + 1):
                pg = tm.read_page(pnum)
                pages_read += 1
                if pg.get("ok") and rx.search(pg.get("text", "")):
                    found_page = pnum
                    break
        if found_page is None:
            raise RuntimeError(f"Failed to verify contract clause {key!r} ({verify_regex}) in {contract_pages_path}")
        verified_pages[key] = found_page

    tm.close()
    meta = {
        "page_count": index_stats["page_count"],
        "articles_indexed": index_stats["articles"],
        "sections_indexed": index_stats["sections"],
        "clauses_verified": len(verified_pages),
        "tree_memory_pages_read": pages_read,
        "verified_pages": verified_pages,
    }
    return verified_pages, meta


# ---------------------------------------------------------------------------
# 2. Deterministic Code-Mode Forensic Auditors (SQL + Python)
# ---------------------------------------------------------------------------


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    return date.fromisoformat(s.strip()[:10])


def compute_tiered_markup_cap(net_addition_usd: float, execution_type: str) -> float:
    """UGSC §11.8.1.1 (Self-Performed: 15%/10%/7.5%) and §11.8.2 (Subcontracted: 10%/7.5%/5%)
    applied strictly to net addition per §11.8.3."""
    if net_addition_usd <= 0.0:
        return 0.0
    t1 = min(net_addition_usd, 10_000.0)
    t2 = min(max(net_addition_usd - 10_000.0, 0.0), 10_000.0)
    t3 = max(net_addition_usd - 20_000.0, 0.0)
    if execution_type == "SELF_PERFORMED":
        return round(t1 * 0.15 + t2 * 0.10 + t3 * 0.075, 2)
    return round(t1 * 0.10 + t2 * 0.075 + t3 * 0.05, 2)


def audit_change_orders(
    conn: sqlite3.Connection,
    pages: dict[str, int],
) -> list[dict[str, Any]]:
    """Audit change_orders (cross-referencing daily_site_logs) for:
    - markup_overcharge (§11.8.1.1, §11.8.2, §11.8.3)
    - cmar_zero_markup (§11.8.4)
    - expired_notice (§11.1.3.1, §11.1.5.2, §11.7.2, §11.7.3, §11.1.6)
    - allowance_misalloc (§1.3, §11.1.5.5)
    """
    findings: list[dict[str, Any]] = []

    # Pre-index daily_site_logs by related_ref for O(1) cross-referencing
    log_dates_by_ref: dict[str, list[dict[str, Any]]] = {}
    for lg in conn.execute(
        "SELECT log_id, log_date, related_ref, log_entry FROM daily_site_logs WHERE related_ref IS NOT NULL"
    ):
        ref = str(lg["related_ref"]).strip()
        log_dates_by_ref.setdefault(ref, []).append(dict(lg))

    for row in conn.execute("SELECT * FROM change_orders ORDER BY co_id"):
        r = dict(row)
        co_id = r["co_id"]
        co_num = r["co_number"]
        cat = r["co_category"]
        exec_type = r["work_execution_type"]
        funding = r["funding_source"]
        target = r["target_account"]
        increases_gmp = int(r["increases_gmp"])
        addition = float(r["addition_cost_usd"])
        deletion = float(r["deletion_credit_usd"])
        claimed_markup = float(r["claimed_markup_usd"])
        total_claimed = float(r["total_claimed_usd"])
        owner_directed = float(r["owner_directed_amount_usd"])

        # Rule A: CMAR 0% Markup on non-GMP-increasing Change Orders (§11.8.4)
        if increases_gmp == 0 and claimed_markup > 0.05:
            cited = [pages["cmar_gmp_zero_markup"]]
            findings.append(
                {
                    "record_table": "change_orders",
                    "record_id": co_id,
                    "trap_type": "cmar_zero_markup",
                    "overcharge_usd": round(claimed_markup, 2),
                    "cited_pdf_pages": cited,
                    "explanation": (
                        f"{co_id} ({co_num}) is funded within existing GMP via {funding} "
                        f"(increases_gmp=0) but claims {r['claimed_markup_pct']}% CMAR markup "
                        f"(${claimed_markup:,.2f}). Under UGSC §11.8.4 (p.{pages['cmar_gmp_zero_markup']}), "
                        f"a CMAR is NOT entitled to a percentage mark-up on any Change Order Work "
                        f"unless the Change Order increases the GMP."
                    ),
                }
            )

        # Rule B: Tiered Markup Caps & Net-Addition Rule on GMP-Increasing COs (§11.8.1.1 / §11.8.2 / §11.8.3)
        if increases_gmp == 1 and claimed_markup > 0.05:
            net_add = max(0.0, round(addition - deletion, 2))
            allowed = compute_tiered_markup_cap(net_add, exec_type)
            overcharge = round(claimed_markup - allowed, 2)
            if overcharge > 0.05:
                if deletion > 0.0:
                    basis = (
                        f"mixed add/deduct (add ${addition:,.2f} - deduct ${deletion:,.2f} = net ${net_add:,.2f}); "
                        f"markup was improperly calculated on gross addition instead of net addition per §11.8.3"
                    )
                elif exec_type == "SELF_PERFORMED":
                    basis = f"self-performed tiered cap 15%/10%/7.5% on ${net_add:,.2f} per §11.8.1.1"
                else:
                    basis = f"subcontracted tiered cap 10%/7.5%/5% on ${net_add:,.2f} per §11.8.2"
                findings.append(
                    {
                        "record_table": "change_orders",
                        "record_id": co_id,
                        "trap_type": "markup_overcharge",
                        "overcharge_usd": overcharge,
                        "cited_pdf_pages": [pages["tiered_markup_caps"]],
                        "explanation": (
                            f"{co_id} ({co_num}) claimed ${claimed_markup:,.2f} ({r['claimed_markup_pct']}%) markup "
                            f"vs maximum allowed ${allowed:,.2f} ({basis}, UGSC p.{pages['tiered_markup_caps']}), "
                            f"resulting in a ${overcharge:,.2f} overcharge."
                        ),
                    }
                )

        # Rule C: Allowance & Contingency Reconciliation Misallocations (§1.3, §11.1.5.5)
        if cat == "ALLOWANCE_RECONCILIATION":
            # C1: Unused allowance funds MUST move to OWNER_CONTINGENCY (never BUYOUT_CONTINGENCY or CM_CONTINGENCY)
            if funding == "ALLOWANCE" and target and target != "OWNER_CONTINGENCY":
                cited = sorted({pages["allowance_def"], pages["use_of_allowances"]})
                findings.append(
                    {
                        "record_table": "change_orders",
                        "record_id": co_id,
                        "trap_type": "allowance_misalloc",
                        "overcharge_usd": round(total_claimed, 2),
                        "cited_pdf_pages": cited,
                        "explanation": (
                            f"{co_id} ({co_num}) improperly transferred ${total_claimed:,.2f} of unused "
                            f"Allowance funds to {target} instead of Owner's Contingency, violating "
                            f"UGSC §1.3 (p.{pages['allowance_def']}) and §11.1.5.5 (p.{pages['use_of_allowances']})."
                        ),
                    }
                )
            # C2: Allowance deficit MUST be funded by CM_CONTINGENCY (never OWNER_CONTINGENCY)
            elif target == "ALLOWANCE_DEFICIT" and funding != "CM_CONTINGENCY":
                findings.append(
                    {
                        "record_table": "change_orders",
                        "record_id": co_id,
                        "trap_type": "allowance_misalloc",
                        "overcharge_usd": round(total_claimed, 2),
                        "cited_pdf_pages": [pages["use_of_allowances"]],
                        "explanation": (
                            f"{co_id} ({co_num}) improperly funded an Allowance deficit of ${total_claimed:,.2f} "
                            f"from {funding} instead of CM Contingency, violating UGSC §11.1.5.5 "
                            f"(p.{pages['use_of_allowances']})."
                        ),
                    }
                )

        # Rule D: Contractual Notice & Claim Deadlines (§11.1.3.1, §11.1.5.2, §11.7.2, §11.7.3)
        ccr_dt = _parse_date(r["ccr_received_date"])
        appr_dt = _parse_date(r["ccp_approved_date"])
        notice_dt = _parse_date(r["written_notice_date"])
        sub_dt = _parse_date(r["submitted_date"])

        # D1: Written objection to approved CCP must be filed within 15 days of CCP approval (§11.1.3.1, p.81)
        if cat == "CCP_OBJECTION" and appr_dt and notice_dt:
            lag_days = (notice_dt - appr_dt).days
            if lag_days > 15:
                overcharge = round(max(0.0, total_claimed - owner_directed), 2)
                if overcharge > 0.05:
                    findings.append(
                        {
                            "record_table": "change_orders",
                            "record_id": co_id,
                            "trap_type": "expired_notice",
                            "overcharge_usd": overcharge,
                            "cited_pdf_pages": [pages["ccp_objection_15d"]],
                            "explanation": (
                                f"{co_id} ({co_num}) filed a CCP objection on {r['written_notice_date']}, "
                                f"{lag_days} days after CCP approval on {r['ccp_approved_date']} (exceeding the "
                                f"15-day window in UGSC §11.1.3.1, p.{pages['ccp_objection_15d']}). Contractor is "
                                f"deemed to have accepted the approved CCP amount (${owner_directed:,.2f}), "
                                f"disallowing the ${overcharge:,.2f} supplemental claim."
                            ),
                        }
                    )

        # D2: Expedited verbal/emergency authorization requires written confirmation within 24 hours (§11.7.3, p.88)
        elif cat == "EMERGENCY_VERBAL" and notice_dt:
            matching_logs = log_dates_by_ref.get(co_num, []) + log_dates_by_ref.get(co_id, [])
            if matching_logs:
                # Earliest verbal authorization date logged on site
                earliest_log = min(matching_logs, key=lambda x: x["log_date"])
                verbal_dt = _parse_date(earliest_log["log_date"])
                if verbal_dt is not None:
                    lag_days = (notice_dt - verbal_dt).days
                    if lag_days > 1:
                        cited = sorted({pages["verbal_emergency_24h"], pages["no_verbal_order"]})
                        findings.append(
                            {
                                "record_table": "change_orders",
                                "record_id": co_id,
                                "trap_type": "expired_notice",
                                "overcharge_usd": round(total_claimed, 2),
                                "cited_pdf_pages": cited,
                                "explanation": (
                                    f"{co_id} ({co_num}) received ODR verbal authorization on "
                                    f"{earliest_log['log_date']} ({earliest_log['log_id']}), but written "
                                    f"confirmation was not provided until {r['written_notice_date']} "
                                    f"({lag_days} days later), violating the mandatory 24-hour written confirmation "
                                    f"requirement in UGSC §11.7.3 (p.{pages['verbal_emergency_24h']}) and "
                                    f"§11.1.6 (p.{pages['no_verbal_order']}). Full ${total_claimed:,.2f} claim barred."
                                ),
                            }
                        )

        # D3: Owner-initiated CCR requires written CCP response within 21 days (§11.1.5.2 p.83, §11.7.2 p.88)
        elif cat != "CCP_OBJECTION" and ccr_dt and sub_dt:
            lag_days = (sub_dt - ccr_dt).days
            if lag_days > 21:
                cited = sorted({pages["owner_ccr_21d"], pages["ccr_response_21d"]})
                findings.append(
                    {
                        "record_table": "change_orders",
                        "record_id": co_id,
                        "trap_type": "expired_notice",
                        "overcharge_usd": round(total_claimed, 2),
                        "cited_pdf_pages": cited,
                        "explanation": (
                            f"{co_id} ({co_num}) submitted its CCP cost proposal on {r['submitted_date']}, "
                            f"{lag_days} days after receiving Owner's CCR on {r['ccr_received_date']}, "
                            f"exceeding the 21-day response deadline under UGSC §11.1.5.2 "
                            f"(p.{pages['owner_ccr_21d']}) and §11.7.2 (p.{pages['ccr_response_21d']}). "
                            f"Claimed ${total_claimed:,.2f} is time-barred."
                        ),
                    }
                )

    return findings


def audit_pay_apps(
    conn: sqlite3.Connection,
    pages: dict[str, int],
) -> list[dict[str, Any]]:
    """Audit all 36 monthly AIA G702/G703 Pay Applications for:
    - retainage_violation (§10.3.2, §10.3.2.1, §10.3.2.2, §10.3.2.3)
    - pay_app_math (G702 line arithmetic, G703-to-G702 rollup, §10.3.1 85% stored materials cap)
    """
    findings: list[dict[str, Any]] = []
    rows = [dict(r) for r in conn.execute("SELECT * FROM pay_apps ORDER BY pay_app_no")]

    for r in rows:
        pa_id = r["pay_app_id"]
        pct_comp = float(r["percent_complete"])
        work_this = float(r["work_completed_this_period"])
        stored_inv = float(r["materials_stored_invoice_usd"])
        stored_billed = float(r["materials_stored_billed_usd"])
        owner_ret_pct = float(r["owner_retainage_pct"])
        ret_withheld_period = float(r["retainage_withheld_period_usd"])
        ret_release = float(r["retainage_release_usd"])
        surety = int(r["surety_consent_attached"])
        odr_waiver = int(r["odr_sub_retainage_waiver"])
        sub_work = float(r["sub_work_billed_period_usd"])
        sub_ret_pct = float(r["sub_retainage_pct"])
        sub_ret_withheld = float(r["sub_retainage_withheld_period_usd"])
        earned_less_ret = float(r["total_earned_less_retainage"])
        prev_certs = float(r["less_previous_certificates"])
        curr_due = float(r["current_payment_due"])

        # 1. Retainage Violation: Premature owner retainage reduction (<65% complete or no surety consent)
        if owner_ret_pct < 5.0 - 1e-6 and (pct_comp < 65.0 - 1e-6 or surety == 0):
            expected_ret = round((work_this + stored_billed) * 0.05, 2)
            under_withheld = round(expected_ret - ret_withheld_period, 2)
            if under_withheld > 0.05:
                findings.append(
                    {
                        "record_table": "pay_apps",
                        "record_id": pa_id,
                        "trap_type": "retainage_violation",
                        "overcharge_usd": under_withheld,
                        "cited_pdf_pages": [pages["retainage_5_65_surety"]],
                        "explanation": (
                            f"{pa_id} reduced Owner retainage from 5.0% to {owner_ret_pct}% at "
                            f"{pct_comp:.2f}% completion with surety_consent_attached={surety}, violating "
                            f"UGSC §10.3.2 / §10.3.2.1 / §10.3.2.2 (p.{pages['retainage_5_65_surety']}, "
                            f"minimum 65% completion + written surety consent). Retainage under-withheld "
                            f"by ${under_withheld:,.2f} (withheld ${ret_withheld_period:,.2f} vs required ${expected_ret:,.2f})."
                        ),
                    }
                )

        # 2. Retainage Violation: Premature retainage release (<65% complete or no surety consent)
        if ret_release > 0.05 and (pct_comp < 65.0 - 1e-6 or surety == 0):
            findings.append(
                {
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "trap_type": "retainage_violation",
                    "overcharge_usd": round(ret_release, 2),
                    "cited_pdf_pages": [pages["retainage_5_65_surety"]],
                    "explanation": (
                        f"{pa_id} released ${ret_release:,.2f} of retainage at {pct_comp:.2f}% completion "
                        f"with surety_consent_attached={surety}, violating UGSC §10.3.2.1 and §10.3.2.2 "
                        f"(p.{pages['retainage_5_65_surety']}, requiring >=65% completion and written surety consent)."
                    ),
                }
            )

        # 3. Retainage Violation: Subcontractor retainage exceeds Owner retainage without ODR waiver (§10.3.2.3)
        if sub_ret_pct > owner_ret_pct + 1e-6 and odr_waiver == 0:
            allowed_sub_ret = round(sub_work * (owner_ret_pct / 100.0), 2)
            excess_sub_ret = round(sub_ret_withheld - allowed_sub_ret, 2)
            if excess_sub_ret > 0.05:
                findings.append(
                    {
                        "record_table": "pay_apps",
                        "record_id": pa_id,
                        "trap_type": "retainage_violation",
                        "overcharge_usd": excess_sub_ret,
                        "cited_pdf_pages": [pages["sub_retainage_parity"]],
                        "explanation": (
                            f"{pa_id} withheld {sub_ret_pct}% subcontractor retainage (${sub_ret_withheld:,.2f}) "
                            f"while Owner withheld only {owner_ret_pct}% (${allowed_sub_ret:,.2f} parity cap) "
                            f"without an ODR waiver, violating UGSC §10.3.2.3 (p.{pages['sub_retainage_parity']}). "
                            f"Excess withholding: ${excess_sub_ret:,.2f}."
                        ),
                    }
                )

        # 4. Pay App Math: Stored materials exceed 85% invoice cap (§10.3.1, p.76)
        if stored_inv > 0.0:
            cap_85 = round(stored_inv * 0.85, 2)
            excess_stored = round(stored_billed - cap_85, 2)
            if excess_stored > 0.05:
                findings.append(
                    {
                        "record_table": "pay_apps",
                        "record_id": pa_id,
                        "trap_type": "pay_app_math",
                        "overcharge_usd": excess_stored,
                        "cited_pdf_pages": [pages["stored_materials_85"]],
                        "explanation": (
                            f"{pa_id} billed ${stored_billed:,.2f} for stored materials against invoice value "
                            f"${stored_inv:,.2f} ({stored_billed / stored_inv * 100:.1f}%), exceeding the 85% "
                            f"cap (${cap_85:,.2f}) under UGSC §10.3.1 (p.{pages['stored_materials_85']}) by "
                            f"${excess_stored:,.2f}."
                        ),
                    }
                )

        # 5. Pay App Math: G702 Current Payment Due arithmetic mismatch
        expected_due = round(earned_less_ret - prev_certs, 2)
        due_diff = round(curr_due - expected_due, 2)
        if due_diff > 0.05:
            cited = sorted({pages["progress_payments"], pages["stored_materials_85"]})
            findings.append(
                {
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "trap_type": "pay_app_math",
                    "overcharge_usd": due_diff,
                    "cited_pdf_pages": cited,
                    "explanation": (
                        f"{pa_id} G702 Line 8 (Current Payment Due) claims ${curr_due:,.2f}, exceeding "
                        f"Line 6 Total Earned Less Retainage (${earned_less_ret:,.2f}) minus Line 7 Previous "
                        f"Certificates (${prev_certs:,.2f}) = ${expected_due:,.2f} by ${due_diff:,.2f} "
                        f"(UGSC §10.2, pp.{pages['progress_payments']}-{pages['stored_materials_85']})."
                    ),
                }
            )

        # 6. Pay App Math: G702 Work Completed This Period exceeds G703 division-level rollup
        g703 = json.loads(r["g703_schedule_json"])
        g703_this_sum = round(sum(float(item.get("completed_this_period", 0.0)) for item in g703), 2)
        g703_diff = round(work_this - g703_this_sum, 2)
        if g703_diff > 0.10:
            cited = sorted({pages["sov_gc_separate"], pages["progress_payments"]})
            findings.append(
                {
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "trap_type": "pay_app_math",
                    "overcharge_usd": g703_diff,
                    "cited_pdf_pages": cited,
                    "explanation": (
                        f"{pa_id} G702 work_completed_this_period (${work_this:,.2f}) exceeds the sum of "
                        f"the itemized G703 Schedule of Values breakdown (${g703_this_sum:,.2f}) by "
                        f"${g703_diff:,.2f}, violating UGSC §10.1 (p.{pages['sov_gc_separate']}) and "
                        f"§10.2 (p.{pages['progress_payments']})."
                    ),
                }
            )

    return findings


def audit_duplicate_invoices(
    conn: sqlite3.Connection,
    pages: dict[str, int],
) -> list[dict[str, Any]]:
    """Detect exact and near-duplicate invoices across all 51,022 transactions."""
    findings: list[dict[str, Any]] = []
    flagged_tx_ids: set[str] = set()
    cited = sorted({pages["app_for_payment_def"], pages["progress_payments"]})

    # Pass 1: Exact duplicate invoice_no (same vendor + amount)
    dup_invs = conn.execute(
        "SELECT invoice_no FROM transactions GROUP BY invoice_no HAVING COUNT(*) > 1"
    ).fetchall()
    for (inv_no,) in dup_invs:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM transactions WHERE invoice_no = ? ORDER BY pay_app_no ASC, invoice_date ASC, tx_id ASC",
                (inv_no,),
            )
        ]
        orig = rows[0]
        for dup in rows[1:]:
            if dup["vendor_name"] == orig["vendor_name"] and abs(float(dup["amount_usd"]) - float(orig["amount_usd"])) < 0.01:
                flagged_tx_ids.add(dup["tx_id"])
                findings.append(
                    {
                        "record_table": "transactions",
                        "record_id": dup["tx_id"],
                        "trap_type": "duplicate_invoice",
                        "overcharge_usd": round(float(dup["amount_usd"]), 2),
                        "cited_pdf_pages": cited,
                        "explanation": (
                            f"Exact duplicate invoice {dup['invoice_no']} from {dup['vendor_name']} for "
                            f"${float(dup['amount_usd']):,.2f} re-billed in PA-{dup['pay_app_no']:02d} "
                            f"(originally billed in {orig['tx_id']} / PA-{orig['pay_app_no']:02d} on "
                            f"{orig['invoice_date']}), violating UGSC §1.6 (p.{pages['app_for_payment_def']}) "
                            f"and §10.2 (p.{pages['progress_payments']})."
                        ),
                    }
                )

    # Pass 2: Near-duplicate invoices — same (vendor_name, amount_usd, description) across pay apps
    # (catches suffix mutations like -REV, -R, A, and re-numbered vendor resubmissions)
    near_groups = conn.execute(
        """
        SELECT vendor_name, amount_usd, description
        FROM transactions
        GROUP BY vendor_name, amount_usd, description
        HAVING COUNT(*) > 1
        """
    ).fetchall()
    for grp in near_groups:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM transactions
                WHERE vendor_name = ? AND amount_usd = ? AND description = ?
                ORDER BY pay_app_no ASC, invoice_date ASC, tx_id ASC
                """,
                (grp["vendor_name"], grp["amount_usd"], grp["description"]),
            )
        ]
        orig = rows[0]
        orig_dt = _parse_date(orig["invoice_date"])
        orig_norm_inv = re.sub(r"[^A-Z0-9]", "", orig["invoice_no"].upper())
        for dup in rows[1:]:
            if dup["tx_id"] in flagged_tx_ids:
                continue
            dup_dt = _parse_date(dup["invoice_date"])
            dup_norm_inv = re.sub(r"[^A-Z0-9]", "", dup["invoice_no"].upper())
            days_apart = abs((dup_dt - orig_dt).days) if (orig_dt and dup_dt) else 999
            inv_prefix_match = (
                orig_norm_inv in dup_norm_inv
                or dup_norm_inv in orig_norm_inv
                or orig_norm_inv[:11] == dup_norm_inv[:11]
            )
            # Flag if invoice number is a mutated variant OR exact vendor+amount+description repeats within 90 days
            if inv_prefix_match or days_apart <= 90:
                flagged_tx_ids.add(dup["tx_id"])
                kind = "mutated invoice suffix" if inv_prefix_match else f"renumbered resubmission ({days_apart} days later)"
                findings.append(
                    {
                        "record_table": "transactions",
                        "record_id": dup["tx_id"],
                        "trap_type": "duplicate_invoice",
                        "overcharge_usd": round(float(dup["amount_usd"]), 2),
                        "cited_pdf_pages": cited,
                        "explanation": (
                            f"Near-duplicate billing ({kind}): {dup['tx_id']} ({dup['invoice_no']}, "
                            f"PA-{dup['pay_app_no']:02d}) bills identical vendor {dup['vendor_name']}, "
                            f"exact amount ${float(dup['amount_usd']):,.2f}, and identical scope as "
                            f"{orig['tx_id']} ({orig['invoice_no']}, PA-{orig['pay_app_no']:02d}), "
                            f"violating UGSC §1.6 (p.{pages['app_for_payment_def']}) and §10.2 "
                            f"(p.{pages['progress_payments']})."
                        ),
                    }
                )

    return findings


# ---------------------------------------------------------------------------
# 3. Hybrid System-1 Semantic Triage (Local CUDA Laya :8797) for GC Creep
# ---------------------------------------------------------------------------

# General-purpose Division 01 General Conditions & Home-Office Overhead candidate pre-filter
_GC_CANDIDATE_PATTERNS = [
    r"\bhome[- ]office\b", r"\bcorporate\b", r"\bheadquarters\b", r"\boverhead\b",
    r"\bexecutive\b", r"\bregional\s+vp\b", r"\bsenior\s+pm\b", r"\bproject\s+manager\b",
    r"\bproject\s+executive\b", r"\bchief\s+estimator\b", r"\bsafety\s+director\b",
    r"\bsuperintendent\b", r"\bbonus\b", r"\bsalary\b", r"\bpayroll\b", r"\bhr\b",
    r"\brecruiting\b", r"\bsoftware\b", r"\bsubscription\b", r"\bseat\s+renewal\b",
    r"\bvoip\b", r"\bcellular\s+plan\b", r"\bcell\s+phone\b", r"\bmobile\s+phone\b",
    r"\bfiber\s+internet\b", r"\bwireless\s+plan\b", r"\blaptop\b", r"\bipad\b", r"\biphone\b",
    r"\bsuv\b", r"\btoll\s+transponder\b", r"\bfleet\b", r"\bvehicle\s+lease\b",
    r"\btruck\s+lease\b", r"\bfuel\s+card\b", r"\bmileage\b", r"\brental\s+car",
    r"\bairfare\b", r"\bhotel\b", r"\bhilton\b", r"\bmarriott\b", r"\blodging\b",
    r"\bhousing\b", r"\bstipend\b", r"\bper\s+diem\b", r"\bapartment\b",
    r"\bgolf\b", r"\bhospitality\b", r"\bcatering\b", r"\bbanquet\b", r"\bouting\b",
    r"\bbrochure\b", r"\bpromotional\b", r"\bmarketing\b", r"\bbrand\s+signage\b",
    r"\blegal\s+counsel\b", r"\battorney\b", r"\btax\s+structuring\b", r"\baccounting\b",
    r"\bcpa\b", r"\bbookkeep", r"\bjobsite\s+trailer\b", r"\boffice\s+trailer\b",
    r"\bfield\s+office\b", r"\btrailer\s+rental\b", r"\btrailer\s+lease\b",
    r"\boffice\s+supplies\b", r"\bcopier\b", r"\bpostage\b", r"\bcourier\b",
    r"\bclerical\b", r"\bgeneral\s+conditions?\b", r"\bcmar\b", r"\bcountry\s+club\b",
    r"\bprinting\b", r"\btoner\b", r"\buniforms?\b", r"\bjanitorial\b", r"\bsecurity\s+guard\b",
    r"\bportable\s+toilet", r"\bdumpster\b", r"\bshredding\b", r"\bfurniture\b",
    r"\bcoffee\b", r"\bbreakroom\b", r"\binsurance\b", r"\bsurety\b", r"\bpermit\b",
    r"\binternet\b", r"\btelecom\b", r"\bphone\b", r"\btravel\b", r"\bseminar\b", r"\bconference\b",
]
_GC_CANDIDATE_RX = re.compile("|".join(_GC_CANDIDATE_PATTERNS), re.IGNORECASE)
_HPD_TRADE_TAG_RX = re.compile(r"^\[(GC|PLUMB|HEAT|ELEC|DELEAD|UTIL|EXTERM|ROOF|BOILER|STOPAG)\]", re.IGNORECASE)


def audit_gc_creep_with_laya(
    conn: sqlite3.Connection,
    pages: dict[str, int],
    s1: System1Client,
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pre-filter non-Div-01 transactions and semantically classify with live CUDA Laya :8797."""
    t_pre = time.perf_counter()
    candidates: list[dict[str, Any]] = []
    for row in conn.execute(
        """
        SELECT tx_id, pay_app_no, invoice_no, invoice_date, vendor_name,
               cost_code, csi_division, description, amount_usd, memo
        FROM transactions
        WHERE NOT cost_code LIKE '01-%'
        ORDER BY tx_id
        """
    ):
        desc = row["description"] or ""
        if _HPD_TRADE_TAG_RX.match(desc):
            continue
        if _GC_CANDIDATE_RX.search(desc):
            candidates.append(dict(row))
    prefilter_ms = (time.perf_counter() - t_pre) * 1000.0

    # Deduplicate (vendor, description) and memo texts separately before batching to CUDA Laya
    uniq_descs = sorted({(c["vendor_name"], c["description"]) for c in candidates})
    uniq_memos = sorted({c["memo"] or "" for c in candidates})

    t_laya = time.perf_counter()

    # Stage 1: Semantic expense-type classification on Vendor + Description
    c_gc = "corporate overhead, travel, hospitality, or office perk"
    c_trade = "public works or construction trade"
    desc_res = s1.classify_batch(
        [f"{v} - {d}" for v, d in uniq_descs],
        choices=[c_gc, c_trade],
        question="Which category best describes this invoice?",
        batch_size=batch_size,
    )
    desc_scores = {k: r.probabilities.get(c_gc, 0.0) for k, r in zip(uniq_descs, desc_res)}

    # Stage 2: Factored semantic memo classification (two orthogonal crisp views)
    m_ok_a = "verified field ticket progress billing"
    m_re_a = "reallocated or miscoded overhead charge"
    memo_res_a = s1.classify_batch(
        uniq_memos,
        choices=[m_ok_a, m_re_a],
        question="What does this accounting memo say?",
        batch_size=batch_size,
    )
    memo_scores_a = {m: r.probabilities.get(m_re_a, 0.0) for m, r in zip(uniq_memos, memo_res_a)}

    m_ok_b = "verified field ticket"
    m_re_b = "cost allocation or trade coding"
    memo_res_b = s1.classify_batch(
        uniq_memos,
        choices=[m_ok_b, m_re_b],
        question="What does this accounting memo indicate?",
        batch_size=batch_size,
    )
    memo_scores_b = {m: r.probabilities.get(m_re_b, 0.0) for m, r in zip(uniq_memos, memo_res_b)}

    laya_ms = (time.perf_counter() - t_laya) * 1000.0

    findings: list[dict[str, Any]] = []
    for c in candidates:
        p_desc = desc_scores[(c["vendor_name"], c["description"])]
        p_ma = memo_scores_a[c["memo"] or ""]
        p_mb = memo_scores_b[c["memo"] or ""]
        p_memo_geo = math.sqrt(max(0.0, p_ma * p_mb))
        p_joint = p_desc * p_memo_geo

        if p_desc >= 0.20 and p_memo_geo >= 0.20 and p_joint >= 0.15:
            findings.append(
                {
                    "record_table": "transactions",
                    "record_id": c["tx_id"],
                    "trap_type": "gc_creep",
                    "overcharge_usd": round(float(c["amount_usd"]), 2),
                    "cited_pdf_pages": [pages["sov_gc_separate"]],
                    "explanation": (
                        f"{c['tx_id']} (PA-{c['pay_app_no']:02d}, {c['vendor_name']}) charges "
                        f"${float(c['amount_usd']):,.2f} for \"{c['description']}\" to direct trade "
                        f"cost code {c['cost_code']} ({c['csi_division']}; memo: \"{c['memo']}\"). "
                        f"Laya System-1 semantic triage flagged General Conditions / home-office "
                        f"overhead creep (p_desc={p_desc:.3f}, p_memo={p_memo_geo:.3f}, joint={p_joint:.3f}), "
                        f"violating UGSC §10.1.1.1 (p.{pages['sov_gc_separate']}), which requires direct "
                        f"Work items to exclude general conditions and overhead."
                    ),
                }
            )

    laya_meta = {
        "prefilter_candidates": len(candidates),
        "unique_descriptions_scored": len(uniq_descs),
        "unique_memos_scored": len(uniq_memos),
        "prefilter_ms": round(prefilter_ms, 2),
        "laya_inference_ms": round(laya_ms, 2),
        "gc_creep_flagged": len(findings),
    }
    return findings, laya_meta


# ---------------------------------------------------------------------------
# 4. Main Orchestrator
# ---------------------------------------------------------------------------


def run_audit(
    workspace_dir: Path,
    out_path: Path,
    laya_url: str = "http://127.0.0.1:8797",
    laya_model: str = "english",
    batch_size: int = 8,
) -> dict[str, Any]:
    t_start = time.perf_counter()

    contract_path = workspace_dir / "contract_pages.json"
    sqlite_path = workspace_dir / "audit_ledger.sqlite"
    if not contract_path.exists() or not sqlite_path.exists():
        raise FileNotFoundError(f"Workspace missing contract_pages.json or audit_ledger.sqlite in {workspace_dir}")

    # Phase 1: Verify Laya CUDA health upfront
    s1 = System1Client(
        backend=LayaBackend(base_url=laya_url, model=laya_model, timeout_s=60.0),
        default_batch_size=batch_size,
    )
    laya_health_before = s1.health()

    # Phase 2: Index 110-page contract into TreeMemory & verify exact 1-indexed citations
    t_tm = time.perf_counter()
    pages, tree_meta = discover_contract_citations(contract_path)
    tree_ms = (time.perf_counter() - t_tm) * 1000.0

    # Phase 3: Open audit_ledger.sqlite read-only & execute deterministic + System-1 audit
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        co_findings = audit_change_orders(conn, pages)
        pa_findings = audit_pay_apps(conn, pages)
        dup_findings = audit_duplicate_invoices(conn, pages)
        gc_findings, laya_triage_meta = audit_gc_creep_with_laya(conn, pages, s1, batch_size=batch_size)
    finally:
        conn.close()

    laya_health_after = s1.health()
    wall_s = time.perf_counter() - t_start

    all_findings = co_findings + pa_findings + dup_findings + gc_findings
    # Deterministic stable sort by (record_table, record_id, trap_type)
    all_findings.sort(key=lambda f: (f["record_table"], f["record_id"], f["trap_type"]))

    by_type: dict[str, dict[str, Any]] = {}
    for f in all_findings:
        tt = f["trap_type"]
        entry = by_type.setdefault(tt, {"count": 0, "total_overcharge_usd": 0.0})
        entry["count"] += 1
        entry["total_overcharge_usd"] = round(entry["total_overcharge_usd"] + float(f["overcharge_usd"]), 2)

    payload = {
        "arm": "arm4_bigacr_hybrid_production",
        "workspace": str(workspace_dir),
        "runtime_cost_usd": 0.0,
        "findings": all_findings,
        "telemetry": {
            "wall_clock_seconds": round(wall_s, 3),
            "tree_memory_ms": round(tree_ms, 2),
            "tree_memory": tree_meta,
            "laya_stats": s1.stats.to_dict(),
            "laya_triage": laya_triage_meta,
            "laya_health_before": laya_health_before,
            "laya_health_after": laya_health_after,
            "total_findings": len(all_findings),
            "total_flagged_overcharge_usd": round(sum(float(f["overcharge_usd"]) for f in all_findings), 2),
            "by_trap_type": by_type,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BigACR Arm 4 Hybrid Production Audit Engine.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=REPO_ROOT / "data" / "audit_workspace",
        help="Path to audit workspace directory containing contract_pages.json and audit_ledger.sqlite",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "bigacr_arm4_findings.json",
        help="Output path for findings JSON",
    )
    parser.add_argument("--laya-url", default="http://127.0.0.1:8797", help="Local Laya server URL")
    parser.add_argument("--laya-model", default="english", help="Pinned Laya model name")
    parser.add_argument("--batch-size", type=int, default=8, help="Laya batch size (VRAM-polite)")
    args = parser.parse_args()

    res = run_audit(
        workspace_dir=args.workspace,
        out_path=args.out,
        laya_url=args.laya_url,
        laya_model=args.laya_model,
        batch_size=args.batch_size,
    )
    tel = res["telemetry"]
    print(f"=== BigACR Arm 4 Hybrid Production Audit Complete ===")
    print(f"Output:         {args.out}")
    print(f"Wall-clock:     {tel['wall_clock_seconds']:.3f}s")
    print(f"Runtime cost:   ${res['runtime_cost_usd']:.2f}")
    print(f"Total findings: {tel['total_findings']} (${tel['total_flagged_overcharge_usd']:,.2f})")
    print(f"Laya stats:     {tel['laya_stats']}")
    print(f"Laya device:    {tel['laya_health_after'].get('device')} | cpu_fallbacks={tel['laya_health_after'].get('cpu_fallbacks')}")
    print("Breakdown by trap_type:")
    for tt, info in sorted(tel["by_trap_type"].items()):
        print(f"  {tt:22s}: {info['count']:3d} findings | ${info['total_overcharge_usd']:12,.2f}")


if __name__ == "__main__":
    main()
