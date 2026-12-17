"""BigACR Hybrid Mode Forensic Construction Audit Engine (Reusable Library Module).

Combines all 3 pillars at $0.00 runtime cost:
1. Deterministic Code Mode (SQLite + Python) for tiered markup caps, 0% CMAR GMP rule,
   notice deadlines cross-referenced against daily_site_logs, allowance/buyout rules,
   AIA G702/G703 Pay App math, retainage & stored-materials caps, and duplicate invoices.
2. Epoch-Pinned O(log N) Contract Page Index (`TreeMemory`) over `contract_pages.json`
   for exact verbatim 1-indexed PDF page citations and proofs.
3. Local CUDA System 1 (`Laya` :8797, or pluggable `System1Client` backend) for batched
   semantic triage of General Conditions creep (`gc_creep`) in direct trade cost codes.
"""

from __future__ import annotations

from datetime import date
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

from ._util import atomic_write_text, open_readonly_sqlite
from .rulebook import _estimate_s1_cost_usd
from .system1 import LayaBackend, System1Client
from .tree_memory import TreeMemory


# ---------------------------------------------------------------------------
# 1. Contract Rule & Exact 1-Indexed Page Verification via TreeMemory
# ---------------------------------------------------------------------------


_CLAUSE_SPECS: dict[str, tuple[str, str]] = {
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


def discover_contract_citations(contract_pages_path: Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Index contract_pages.json with TreeMemory and verify exact 1-indexed pages."""
    tm = TreeMemory(":memory:")
    try:
        index_stats = tm.index_pages_json(contract_pages_path)
        verified_pages: dict[str, int] = {}
        pages_read = 0
        for key, (fts_query, verify_regex) in _CLAUSE_SPECS.items():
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
                for pnum in range(1, int(index_stats["page_count"]) + 1):
                    pg = tm.read_page(pnum)
                    pages_read += 1
                    if pg.get("ok") and rx.search(pg.get("text", "")):
                        found_page = pnum
                        break
            if found_page is None:
                raise RuntimeError(
                    f"Failed to verify contract clause {key!r} ({verify_regex}) in {contract_pages_path}"
                )
            verified_pages[key] = found_page

        meta = {
            "page_count": index_stats["page_count"],
            "articles_indexed": index_stats["articles"],
            "sections_indexed": index_stats["sections"],
            "clauses_verified": len(verified_pages),
            "tree_memory_pages_read": pages_read,
            "verified_pages": verified_pages,
        }
        return verified_pages, meta
    finally:
        tm.close()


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


def audit_change_orders(conn: sqlite3.Connection, pages: dict[str, int]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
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

        if increases_gmp == 0 and claimed_markup > 0.05:
            findings.append(
                {
                    "record_table": "change_orders",
                    "record_id": co_id,
                    "trap_type": "cmar_zero_markup",
                    "overcharge_usd": round(claimed_markup, 2),
                    "cited_pdf_pages": [pages["cmar_gmp_zero_markup"]],
                    "explanation": (
                        f"{co_id} ({co_num}) is funded within existing GMP via {funding} "
                        f"(increases_gmp=0) but claims {r['claimed_markup_pct']}% CMAR markup "
                        f"(${claimed_markup:,.2f}). Under UGSC §11.8.4 (p.{pages['cmar_gmp_zero_markup']}), "
                        f"a CMAR is NOT entitled to a percentage mark-up on any Change Order Work "
                        f"unless the Change Order increases the GMP."
                    ),
                }
            )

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

        if cat == "ALLOWANCE_RECONCILIATION":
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

        ccr_dt = _parse_date(r["ccr_received_date"])
        appr_dt = _parse_date(r["ccp_approved_date"])
        notice_dt = _parse_date(r["written_notice_date"])
        sub_dt = _parse_date(r["submitted_date"])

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
        elif cat == "EMERGENCY_VERBAL" and notice_dt:
            matching_logs = log_dates_by_ref.get(co_num, []) + log_dates_by_ref.get(co_id, [])
            if matching_logs:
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


def audit_pay_apps(conn: sqlite3.Connection, pages: dict[str, int]) -> list[dict[str, Any]]:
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

        raw_g703 = r.get("g703_schedule_json")
        if raw_g703:
            try:
                g703 = json.loads(raw_g703) if isinstance(raw_g703, str) else raw_g703
            except Exception as exc:
                raise ValueError(f"{pa_id}: malformed g703_schedule_json: {exc}") from exc
            if not isinstance(g703, list) or not all(isinstance(item, dict) for item in g703):
                raise ValueError(
                    f"{pa_id}: expected g703_schedule_json to be a JSON list of objects, got {type(g703).__name__}"
                )
            g703_this_sum = round(
                sum(float(item.get("completed_this_period") or 0.0) for item in g703), 2
            )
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


def audit_duplicate_invoices(conn: sqlite3.Connection, pages: dict[str, int]) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    flagged_tx_ids: set[str] = set()
    cited = sorted({pages["app_for_payment_def"], pages["progress_payments"]})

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
        anchors_exact: list[dict[str, Any]] = []
        for cand in rows:
            matched_orig: dict[str, Any] | None = None
            for orig in anchors_exact:
                if (
                    cand["vendor_name"] == orig["vendor_name"]
                    and abs(float(cand["amount_usd"]) - float(orig["amount_usd"])) < 0.01
                ):
                    matched_orig = orig
                    break
            if matched_orig is None:
                anchors_exact.append(cand)
                continue
            flagged_tx_ids.add(cand["tx_id"])
            findings.append(
                {
                    "record_table": "transactions",
                    "record_id": cand["tx_id"],
                    "trap_type": "duplicate_invoice",
                    "overcharge_usd": round(float(cand["amount_usd"]), 2),
                    "cited_pdf_pages": cited,
                    "explanation": (
                        f"Exact duplicate invoice {cand['invoice_no']} from {cand['vendor_name']} for "
                        f"${float(cand['amount_usd']):,.2f} re-billed in PA-{cand['pay_app_no']:02d} "
                        f"(originally billed in {matched_orig['tx_id']} / PA-{matched_orig['pay_app_no']:02d} on "
                        f"{matched_orig['invoice_date']}), violating UGSC §1.6 (p.{pages['app_for_payment_def']}) "
                        f"and §10.2 (p.{pages['progress_payments']})."
                    ),
                }
            )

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
        anchors_near: list[tuple[dict[str, Any], date | None, str]] = []
        for cand in rows:
            cand_dt = _parse_date(cand["invoice_date"])
            cand_norm_inv = re.sub(r"[^A-Z0-9]", "", str(cand.get("invoice_no") or "").upper())
            if cand["tx_id"] in flagged_tx_ids:
                continue
            matched_pair: tuple[dict[str, Any], str] | None = None
            for orig, orig_dt, orig_norm_inv in anchors_near:
                days_apart = abs((cand_dt - orig_dt).days) if (orig_dt and cand_dt) else 999
                inv_prefix_match = bool(
                    orig_norm_inv
                    and cand_norm_inv
                    and (
                        orig_norm_inv in cand_norm_inv
                        or cand_norm_inv in orig_norm_inv
                        or (len(orig_norm_inv) >= 6 and len(cand_norm_inv) >= 6 and orig_norm_inv[:11] == cand_norm_inv[:11])
                    )
                )
                if inv_prefix_match or days_apart <= 90:
                    kind = (
                        "mutated invoice suffix"
                        if inv_prefix_match
                        else f"renumbered resubmission ({days_apart} days later)"
                    )
                    matched_pair = (orig, kind)
                    break
            if matched_pair is None:
                anchors_near.append((cand, cand_dt, cand_norm_inv))
                continue
            orig, kind = matched_pair
            flagged_tx_ids.add(cand["tx_id"])
            findings.append(
                {
                    "record_table": "transactions",
                    "record_id": cand["tx_id"],
                    "trap_type": "duplicate_invoice",
                    "overcharge_usd": round(float(cand["amount_usd"]), 2),
                    "cited_pdf_pages": cited,
                    "explanation": (
                        f"Near-duplicate billing ({kind}): {cand['tx_id']} ({cand['invoice_no']}, "
                        f"PA-{cand['pay_app_no']:02d}) bills identical vendor {cand['vendor_name']}, "
                        f"exact amount ${float(cand['amount_usd']):,.2f}, and identical scope as "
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

    uniq_descs = sorted({(c["vendor_name"], c["description"]) for c in candidates})
    uniq_memos = sorted({c["memo"] or "" for c in candidates})

    t_laya = time.perf_counter()
    desc_scores: dict[tuple[str, str], float] = {}
    memo_scores_a: dict[str, float] = {}
    memo_scores_b: dict[str, float] = {}

    if uniq_descs:
        c_gc = "corporate overhead, travel, hospitality, or office perk"
        c_trade = "public works or construction trade"
        desc_res = s1.classify_batch(
            [f"{v} - {d}" for v, d in uniq_descs],
            choices=[c_gc, c_trade],
            question="Which category best describes this invoice?",
            batch_size=batch_size,
        )
        desc_scores = {k: r.probabilities.get(c_gc, 0.0) for k, r in zip(uniq_descs, desc_res)}

    if uniq_memos:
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
        p_desc = desc_scores.get((c["vendor_name"], c["description"]), 0.0)
        p_ma = memo_scores_a.get(c["memo"] or "", 0.0)
        p_mb = memo_scores_b.get(c["memo"] or "", 0.0)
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
# 4. Main Orchestrator & Verbatim Page Proof Builder
# ---------------------------------------------------------------------------


def collect_page_proofs(
    contract_pages_path: Path,
    page_numbers: list[int],
    max_excerpt_chars: int = 500,
) -> dict[str, dict[str, Any]]:
    """Retrieve exact verbatim 1-indexed contract page proof excerpts via TreeMemory."""
    tm = TreeMemory(":memory:")
    try:
        tm.index_pages_json(contract_pages_path)
        proofs: dict[str, dict[str, Any]] = {}
        for pnum in sorted({int(p) for p in page_numbers}):
            pg = tm.read_page(pnum)
            if pg.get("ok"):
                text = str(pg.get("text", ""))
                proofs[str(pnum)] = {
                    "page_number": pnum,
                    "printed_page": pg.get("printed_page"),
                    "headings": pg.get("headings", []),
                    "excerpt": text[:max_excerpt_chars].strip(),
                }
        return proofs
    finally:
        tm.close()


def run_bigacr_audit(
    workspace_dir: str | Path,
    out_path: str | Path | None = None,
    laya_url: str | None = None,
    laya_model: str = "english",
    s1_backend: str = "laya",
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run the ProofLedger / BigACR Hybrid Mode forensic construction GMP audit engine over a workspace."""
    t_start = time.perf_counter()
    ws = Path(workspace_dir).resolve()
    contract_path = ws / "contract_pages.json"
    sqlite_path = ws / "audit_ledger.sqlite"
    if not contract_path.exists() or not sqlite_path.exists():
        raise FileNotFoundError(
            f"Workspace missing contract_pages.json or audit_ledger.sqlite in {ws}"
        )

    bname = (s1_backend or "laya").strip().lower()
    if bname == "laya":
        s1 = System1Client(
            backend=LayaBackend(base_url=laya_url, model=laya_model, timeout_s=60.0),
            default_batch_size=batch_size,
        )
    else:
        # B-C1: Never forward a Laya loopback URL to non-Laya backends (e.g. gemini_decision_2).
        s1 = System1Client(backend=bname, base_url=None, default_batch_size=batch_size)

    laya_health_before = s1.health()

    t_tm = time.perf_counter()
    pages, tree_meta = discover_contract_citations(contract_path)
    tree_ms = (time.perf_counter() - t_tm) * 1000.0

    conn = open_readonly_sqlite(sqlite_path)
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
    all_findings.sort(key=lambda f: (f["record_table"], f["record_id"], f["trap_type"]))

    by_type: dict[str, dict[str, Any]] = {}
    for f in all_findings:
        tt = f["trap_type"]
        entry = by_type.setdefault(tt, {"count": 0, "total_overcharge_usd": 0.0})
        entry["count"] += 1
        entry["total_overcharge_usd"] = round(entry["total_overcharge_usd"] + float(f["overcharge_usd"]), 2)

    runtime_cost_usd = _estimate_s1_cost_usd(s1.backend.name, s1.stats.input_tokens)

    payload: dict[str, Any] = {
        "arm": "arm4_bigacr_hybrid_production",
        "workspace": str(ws),
        "runtime_cost_usd": runtime_cost_usd,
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

    if out_path is not None:
        atomic_write_text(
            out_path,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        )

    return payload


# ProofLedger clean domain alias (preserving run_bigacr_audit for backward compatibility)
run_construction_gmp_audit = run_bigacr_audit
