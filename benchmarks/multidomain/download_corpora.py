#!/usr/bin/env python3
"""
Download and assemble 4 real, free public multi-domain audit corpora for the
Local System 1 Harness multi-domain benchmark suite:

  1. Corpus 1B (gmp_contract_2):
       California State University (CSU) Contract General Conditions for
       Construction Manager at Risk with Guaranteed Maximum Price Projects
       (60-page real public university CMAR/GMP PDF — different markup caps,
       retention release rules, claim deadlines, and audit window vs Texas Tech).

  2. Corpus 2 (cre_lease_cam):
       - ZipRecruiter Santa Monica Business Park Commercial Office Lease
         (SEC EDGAR Exhibit 10.2, ~1 MB / 100+ pages, with real Operating
         Expenses / CAM rules, 3% Management Fee Cap, 5% Controllable Cap,
         Permitted Capital Expenditures exclusions, Base Year 2026, 36.13%
         Tenant's Share, and CPA Audit Rights with >3% overcharge reimbursement).
       - 20,000+ real public building/facilities operating expense rows from
         Checkbook L.A. (Department of General Services — maintenance, custodial,
         contractual services, utilities, leasing, building equipment CapEx,
         energy/water management, deferred maintenance).

  3. Corpus 3 (vendor_procurement):
       - 40,000+ real public vendor payment / disbursement rows from the City
         of Chicago Payments dataset (Socrata `s4vu-giwb`), with real voucher
         numbers, vendor names (including messy real-world variants), check
         dates, amounts, departments, and contract numbers.
       - SCAG Contracts Manual (2024, 77-page real public agency procurement
         policy PDF) with explicit competitive-bidding dollar thresholds
         ($10K micro-purchase, $50K formal), split-purchase ("fragmenting")
         prohibition, sole-source written justification rules, and approval
         limits ($20K Chief Counsel, $200K Regional Council, $250K audit).

  4. Corpus 4 (nightmare_folder):
       Real multi-format chaos folder assembled from downloaded public rows and
       real contract pages containing all 5 messy real-world audit formats:
         (a) Multi-tab .xlsx workbook (Pay_Apps, Vendor_Invoices, Change_Orders)
             with merged/ragged headers, accounting negatives ($4,200.00),
             messy vendor variants, and mixed date formats;
         (b) Ragged .csv with UTF-8 BOM, preamble metadata lines, uncleaned
             currency strings, and inconsistent column counts;
         (c) .docx Field & Accounting Memo with buried email/verbal change
             directive dates and disputed items;
         (d) Real text .pdf contract excerpt (verbatim CSU Articles 6-8);
         (e) Real rasterized scanned image-only .pdf invoice (0 chars from
             pdftotext; readable only via OCR, verified with tesseract).

Zero logins, zero CAPTCHAs, zero third-party Python dependencies (uses Python 3
stdlib + system tools: pdftotext, pdfinfo, pdftoppm, gs, libreoffice, magick,
tesseract).

Usage:
    python3 benchmarks/multidomain/download_corpora.py [--force]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_mod
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.sax.saxutils as xml_utils
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO_ROOT / "data" / "multidomain_raw"
MANIFEST_PATH = OUT_ROOT / "MANIFEST.json"

USER_AGENT = "LocalAuditBench/1.0 (audit-bench@example.com)"

# ---------------------------------------------------------------------------
# Public Source Definitions
# ---------------------------------------------------------------------------

CORPUS_1B_PDF_URL = (
    "https://www.calstate.edu/csu-system/doing-business-with-the-csu/"
    "capital-planning-design-construction/Documents/cgc_cmr.pdf"
)

CORPUS_2_LEASE_URL = (
    "https://www.sec.gov/Archives/edgar/data/1617553/"
    "000161755324000056/ex102-ziprecruitersmbpxoff.htm"
)
CORPUS_2_LA_DOMAIN = "controllerdata.lacity.org"
CORPUS_2_LA_DATASET_ID = "pggv-e4fn"
CORPUS_2_LA_PORTAL_URL = (
    "https://controllerdata.lacity.org/Audits-and-Reports/Checkbook-L-A-Data/pggv-e4fn"
)
CORPUS_2_LA_SELECT = (
    "fiscal_year,department_name,vendor_name,transaction_date,dollar_amount,"
    "account_name,account_code,expenditure_type,inv_num,inv_date,po_num,"
    "description,detailed_item_description,unit_price,unit_of_measure,"
    "quantity,site_location"
)
# Balanced real facilities/CAM & CapEx accounts from LA Department of General Services
CORPUS_2_LA_ACCOUNT_QUOTAS: list[tuple[str, int]] = [
    ("MAINTENANCE MATERIALS, SUPPLIES & SERVICES", 5000),
    ("CONTRACTUAL SERVICES", 5000),
    ("CUSTODIAL SUPPLIES", 3500),
    ("UTILITIES EXPENSE PRIVATE COMPANY", 2500),
    ("LEASING", 2000),
    ("BUILDING EQUIPMENT LIFE CYCLE REPL PROGRAM", 1189),
    ("MUNICIPAL BLDG ENERGY & WATER MGMT & CONSERVATION", 464),
    ("DEFERRED MAINTENANCE PROGRAM", 388),
]

CORPUS_3_CHICAGO_DOMAIN = "data.cityofchicago.org"
CORPUS_3_CHICAGO_DATASET_ID = "s4vu-giwb"
CORPUS_3_CHICAGO_PORTAL_URL = (
    "https://data.cityofchicago.org/Administration-Finance/Payments/s4vu-giwb"
)
CORPUS_3_CHICAGO_WHERE = (
    "voucher_number IS NOT NULL AND department_name IS NOT NULL "
    "AND check_date LIKE '%/%' AND amount IS NOT NULL"
)
CORPUS_3_CHICAGO_TARGET_ROWS = 40000
CORPUS_3_PROC_PDF_URL = (
    "https://scag.ca.gov/sites/default/files/2024-09/contracts_manual.pdf"
)


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "*/*",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"  [skip] {dest.relative_to(REPO_ROOT)} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"  [get]  {url}")
    data = http_get_bytes(url)
    if not data:
        raise RuntimeError(f"Empty response from {url}")
    dest.write_bytes(data)
    print(f"  [save] {dest.relative_to(REPO_ROOT)} ({len(data):,} bytes)")
    return dest


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {proc.stdout[:500]}\nSTDERR: {proc.stderr[:500]}"
        )
    return proc


def render_html_to_pdf(html_src: Path, out_pdf: Path) -> None:
    """Render an HTML (or SEC SGML-wrapped HTML) file to a clean paginated PDF via Chromium."""
    raw_html = html_src.read_text(encoding="utf-8", errors="replace")
    # SEC EDGAR files often wrap <html>...</html> inside <DOCUMENT>...<TEXT>...</TEXT></DOCUMENT>
    m = re.search(r"<html\b.*</html>", raw_html, re.I | re.S)
    clean_html = m.group(0) if m else raw_html
    with tempfile.TemporaryDirectory() as td:
        clean_path = Path(td) / "source.html"
        clean_path.write_text(clean_html, encoding="utf-8")
        run_cmd([
            "chromium",
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            clean_path.as_uri(),
        ])
    if not out_pdf.exists() or out_pdf.stat().st_size == 0:
        raise RuntimeError(f"Chromium failed to render {out_pdf}")


def extract_pdf_pages(pdf_path: Path, out_json: Path) -> dict[str, Any]:
    """Extract verbatim page-by-page text from a PDF via pdfinfo + pdftotext."""
    info = run_cmd(["pdfinfo", str(pdf_path)]).stdout
    m_pages = re.search(r"Pages:\s+(\d+)", info)
    expected_pages = int(m_pages.group(1)) if m_pages else 0

    raw_text = run_cmd(["pdftotext", "-layout", str(pdf_path), "-"]).stdout
    raw_pages = raw_text.split("\f")
    # pdftotext emits a trailing form-feed producing one empty trailing element
    if raw_pages and raw_pages[-1].strip() == "":
        raw_pages = raw_pages[:-1]

    pages_out = []
    char_counts = []
    non_empty = 0
    total_words = 0
    for idx, page_txt in enumerate(raw_pages, start=1):
        cleaned = page_txt.rstrip()
        n_chars = len(cleaned)
        n_words = len(cleaned.split())
        if n_chars > 0:
            non_empty += 1
        char_counts.append(n_chars)
        total_words += n_words
        pages_out.append({
            "page": idx,
            "char_count": n_chars,
            "word_count": n_words,
            "text": cleaned,
        })

    out_json.write_text(json.dumps(pages_out, indent=2, ensure_ascii=False), encoding="utf-8")
    sorted_chars = sorted(char_counts) if char_counts else [0]
    return {
        "page_count": expected_pages or len(pages_out),
        "extracted_pages": len(pages_out),
        "non_empty_pages": non_empty,
        "total_chars": sum(char_counts),
        "total_words": total_words,
        "min_page_chars": sorted_chars[0],
        "median_page_chars": sorted_chars[len(sorted_chars) // 2],
        "max_page_chars": sorted_chars[-1],
        "pages": pages_out,
    }


def detect_clauses(
    pages: list[dict[str, Any]],
    patterns: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Find exact page numbers and sample snippets for each regex clause pattern."""
    found: dict[str, dict[str, Any]] = {}
    for name, pat in patterns.items():
        rx = re.compile(pat, re.I | re.S)
        hit_pages: list[int] = []
        snippets: list[dict[str, Any]] = []
        for p in pages:
            flat = re.sub(r"\s+", " ", p["text"]).strip()
            m = rx.search(flat)
            if m:
                hit_pages.append(p["page"])
                if len(snippets) < 3:
                    start = max(0, m.start() - 80)
                    end = min(len(flat), m.end() + 180)
                    snippets.append({"page": p["page"], "snippet": flat[start:end][:300]})
        found[name] = {
            "page_count": len(hit_pages),
            "pages": hit_pages[:25],
            "sample_snippets": snippets,
        }
    return found


def socrata_fetch_csv_rows(
    domain: str,
    dataset_id: str,
    *,
    where: str | None = None,
    select: str | None = None,
    order: str | None = None,
    max_rows: int = 20000,
    page_size: int = 10000,
) -> tuple[list[str], list[list[str]], list[str]]:
    """Paginate a public Socrata SODA CSV endpoint deterministically."""
    header: list[str] = []
    rows: list[list[str]] = []
    urls_used: list[str] = []
    offset = 0

    while len(rows) < max_rows:
        limit = min(page_size, max_rows - len(rows))
        params: dict[str, str] = {
            "$limit": str(limit),
            "$offset": str(offset),
        }
        if where:
            params["$where"] = where
        if select:
            params["$select"] = select
        if order:
            params["$order"] = order
        url = f"https://{domain}/resource/{dataset_id}.csv?{urllib.parse.urlencode(params)}"
        urls_used.append(url)
        raw = http_get_bytes(url, timeout=90)
        text = raw.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(text))
        batch_header = next(reader, None)
        if not batch_header:
            break
        if not header:
            header = batch_header
        batch = list(reader)
        if not batch:
            break
        rows.extend(batch)
        print(f"    fetched {len(batch):,} rows (total={len(rows):,}, offset={offset:,})")
        if len(batch) < limit:
            break
        offset += len(batch)

    return header, rows, urls_used


# ---------------------------------------------------------------------------
# Corpus 1B — CSU CMAR / GMP Construction Contract PDF
# ---------------------------------------------------------------------------

def build_corpus_1b(force: bool = False) -> dict[str, Any]:
    print("\n=== Corpus 1B: Second Real Public GMP Construction Contract PDF (CSU CMAR) ===")
    cdir = OUT_ROOT / "gmp_contract_2"
    cdir.mkdir(parents=True, exist_ok=True)
    pdf_path = cdir / "csu_cmar_gmp_general_conditions.pdf"
    pages_json = cdir / "csu_cmar_gmp_pages.json"

    download_file(CORPUS_1B_PDF_URL, pdf_path, force=force)
    stats = extract_pdf_pages(pdf_path, pages_json)
    clauses = detect_clauses(
        stats["pages"],
        {
            "guaranteed_maximum_price": r"Guaranteed\s+Maximum\s+Price",
            "tiered_markup_caps_15_10_7": r"fifteen\s*\(15\)\s*percent.{0,120}ten\s*\(10\)\s*percent",
            "trade_subcontractor_markup_7pct": r"seven\s*\(7\)\s*percent",
            "contingency_zero_markup": r"CM.{0,5}s\s+contingency.{0,220}not\s+include\s+mark-?up",
            "retention_5pct_no_partial_release": r"five\s+percent\s+retention|Public\s+Contract\s+Code\s+section\s+10851",
            "stop_payment_notice_125pct": r"125\s+percent\s+of\s+the\s+claim",
            "change_order_procedures": r"Article\s+6\.01|6\.01\s+Change\s+Orders",
            "claim_review_45d_payment_60d": r"not\s+to\s+exceed\s+45\s+days|within\s+60\s+days",
            "claim_waiver_30d_notice_of_completion": r"no\s+later\s+than\s+30\s+Days\s+after.{0,80}Notice\s+of\s+Completion",
            "audit_records_3_years_gov_code": r"three\s*\(3\)\s*years\s+after\s+final\s+payment|8546\.7",
        },
    )

    if stats["non_empty_pages"] < 40:
        raise RuntimeError(f"Expected >= 40 readable pages in CSU CMAR PDF, got {stats['non_empty_pages']}")

    return {
        "corpus_id": "corpus_1b_gmp_contract_2",
        "title": "California State University (CSU) Contract General Conditions for Construction Manager at Risk with Guaranteed Maximum Price Projects",
        "institution": "The California State University — Capital Planning, Design and Construction (CPDC)",
        "source_url": CORPUS_1B_PDF_URL,
        "differences_from_texas_tech_ugsc": [
            "Tiered CM markup cap: 15% on first $50,000 of direct cost, 10% on balance > $50,000, and 7% max on subcontractor tiers (Art. 6.01-b) vs Texas Tech flat 15%/10%/5% structure",
            "Explicit 0% O&P markup on CM contingency changes (Art. 6.01-b)",
            "5% retention with statutory prohibition on partial release prior to completion under Cal. Pub. Cont. Code §10851 + 125% stop-payment-notice withholding (Art. 8.05, 8.08)",
            "California statutory claim schedule: 45-day Trustees' review, 60-day undisputed payment, 30-day post-Notice-of-Completion claim waiver (Art. 7.01)",
            "3-year post-final-payment audit & record retention under Cal. Gov. Code §8546.7 (Art. 4.06) vs Texas Tech 4-year audit window",
        ],
        "files": {
            "pdf": {
                "path": str(pdf_path.relative_to(REPO_ROOT)),
                "bytes": pdf_path.stat().st_size,
                "sha256": sha256_file(pdf_path),
                "page_count": stats["page_count"],
                "non_empty_pages": stats["non_empty_pages"],
                "total_chars": stats["total_chars"],
                "total_words": stats["total_words"],
            },
            "pages_json": {
                "path": str(pages_json.relative_to(REPO_ROOT)),
                "bytes": pages_json.stat().st_size,
                "sha256": sha256_file(pages_json),
            },
        },
        "detected_clauses": clauses,
    }


# ---------------------------------------------------------------------------
# Corpus 2 — CRE Commercial Office Lease (SEC EDGAR) + Real Property/CAM CSV
# ---------------------------------------------------------------------------

def build_corpus_2(force: bool = False) -> dict[str, Any]:
    print("\n=== Corpus 2: Real Commercial Real Estate (CRE) Lease / CAM Audit Corpus ===")
    cdir = OUT_ROOT / "cre_lease_cam"
    cdir.mkdir(parents=True, exist_ok=True)

    lease_htm = cdir / "ziprecruiter_office_lease_ex10_2.htm"
    lease_pdf = cdir / "ziprecruiter_office_lease_ex10_2.pdf"
    lease_pages_json = cdir / "ziprecruiter_office_lease_pages.json"
    cam_csv = cdir / "la_general_services_facilities_expenses.csv"

    # 1. Download verbatim SEC EDGAR Exhibit 10.2 Commercial Office Lease
    download_file(CORPUS_2_LEASE_URL, lease_htm, force=force)

    # Convert SEC HTML to paginated PDF via Chromium so page numbers are exact & reproducible
    if force or not lease_pdf.exists() or lease_pdf.stat().st_size == 0:
        print("  [conv] Rendering SEC EDGAR lease HTML to paginated PDF via Chromium...")
        render_html_to_pdf(lease_htm, lease_pdf)
        print(f"  [save] {lease_pdf.relative_to(REPO_ROOT)} ({lease_pdf.stat().st_size:,} bytes)")

    lease_stats = extract_pdf_pages(lease_pdf, lease_pages_json)
    lease_clauses = detect_clauses(
        lease_stats["pages"],
        {
            "base_year_2026": r"(Calendar\s+year\s+2026.{0,60}Base\s+Year|Base\s+Year.{0,80}2026)",
            "tenants_share_36_13pct": r"Tenant.{0,5}s\s+Share.{0,80}36\.13%",
            "operating_expenses_definition": r"Operating\s+Expenses\s+shall\s+mean|Direct\s+Expenses",
            "management_fee_cap_3pct": r"Management\s+Fee\s+Cap",
            "controllable_expenses_cap_5pct": r"Controllable\s+Operating\s+Expenses.{0,180}five\s+percent\s*\(5%\)",
            "permitted_capital_expenditures_and_exclusions": r"Permitted\s+Capital\s+Expenditures|amortized\s+with\s+interest",
            "audit_rights_and_3pct_overcharge_reimbursement": r"Audit\s+Period|overstated\s+by\s+more\s+than\s+three\s+percent\s*\(3%\)",
            "gross_up_100pct_occupancy": r"grossed\s+up\s+to\s+reflect\s+a\s+one\s+hundred\s+percent\s*\(100%\)\s+occupancy",
        },
    )

    # 2. Download 20,000+ real public building/facilities operating expense rows (Checkbook L.A. General Services)
    api_urls: list[str] = []
    account_counts: dict[str, int] = {}
    if force or not cam_csv.exists() or cam_csv.stat().st_size == 0:
        print("  [get]  Downloading Checkbook L.A. General Services facilities/CAM operating expenses...")
        master_header: list[str] = []
        all_rows: list[list[str]] = []
        for acct, quota in CORPUS_2_LA_ACCOUNT_QUOTAS:
            acct_escaped = acct.replace("'", "''")
            where = (
                f"department_name = 'GENERAL SERVICES' "
                f"AND account_name = '{acct_escaped}' "
                f"AND dollar_amount IS NOT NULL"
            )
            print(f"    account: {acct} (target={quota:,})")
            hdr, rows, urls = socrata_fetch_csv_rows(
                CORPUS_2_LA_DOMAIN,
                CORPUS_2_LA_DATASET_ID,
                where=where,
                select=CORPUS_2_LA_SELECT,
                order="transaction_date DESC, inv_num ASC",
                max_rows=quota,
                page_size=5000,
            )
            api_urls.extend(urls)
            if hdr and not master_header:
                master_header = hdr
            all_rows.extend(rows)
            account_counts[acct] = len(rows)

        with cam_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(master_header)
            w.writerows(all_rows)
        row_count = len(all_rows)
        columns = master_header
        print(f"  [save] {cam_csv.relative_to(REPO_ROOT)} ({row_count:,} rows, {cam_csv.stat().st_size:,} bytes)")
    else:
        print(f"  [skip] {cam_csv.relative_to(REPO_ROOT)} ({cam_csv.stat().st_size:,} bytes)")
        with cam_csv.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            columns = next(reader, [])
            acct_idx = columns.index("account_name") if "account_name" in columns else -1
            row_count = 0
            for r in reader:
                row_count += 1
                if acct_idx >= 0 and acct_idx < len(r):
                    account_counts[r[acct_idx]] = account_counts.get(r[acct_idx], 0) + 1

    if row_count < 10000:
        raise RuntimeError(f"Expected >= 10,000 CRE/facilities expense rows, got {row_count}")

    return {
        "corpus_id": "corpus_2_cre_lease_cam",
        "title": "Commercial Office Lease (SEC EDGAR Exhibit 10.2 — ZipRecruiter Santa Monica Business Park) + Checkbook L.A. General Services Facilities Operating Expenses",
        "sources": {
            "lease_url": CORPUS_2_LEASE_URL,
            "lease_filing": "ZipRecruiter, Inc. Form 10-Q (SEC EDGAR CIK 0001617553, Exhibit 10.2 — Santa Monica Business Park Office Lease)",
            "expenses_portal_url": CORPUS_2_LA_PORTAL_URL,
            "expenses_socrata_domain": CORPUS_2_LA_DOMAIN,
            "expenses_socrata_dataset_id": CORPUS_2_LA_DATASET_ID,
            "expenses_api_endpoint": f"https://{CORPUS_2_LA_DOMAIN}/resource/{CORPUS_2_LA_DATASET_ID}.csv",
            "expenses_api_urls_sample": api_urls[:4] or [
                f"https://{CORPUS_2_LA_DOMAIN}/resource/{CORPUS_2_LA_DATASET_ID}.csv?"
                + urllib.parse.urlencode({
                    "$limit": "5000",
                    "$offset": "0",
                    "$where": f"department_name = 'GENERAL SERVICES' AND account_name = '{acct}' AND dollar_amount IS NOT NULL",
                    "$select": CORPUS_2_LA_SELECT,
                    "$order": "transaction_date DESC, inv_num ASC",
                })
                for acct, _ in CORPUS_2_LA_ACCOUNT_QUOTAS[:2]
            ],
        },
        "files": {
            "lease_html": {
                "path": str(lease_htm.relative_to(REPO_ROOT)),
                "bytes": lease_htm.stat().st_size,
                "sha256": sha256_file(lease_htm),
            },
            "lease_pdf": {
                "path": str(lease_pdf.relative_to(REPO_ROOT)),
                "bytes": lease_pdf.stat().st_size,
                "sha256": sha256_file(lease_pdf),
                "page_count": lease_stats["page_count"],
                "non_empty_pages": lease_stats["non_empty_pages"],
                "total_chars": lease_stats["total_chars"],
                "total_words": lease_stats["total_words"],
            },
            "lease_pages_json": {
                "path": str(lease_pages_json.relative_to(REPO_ROOT)),
                "bytes": lease_pages_json.stat().st_size,
                "sha256": sha256_file(lease_pages_json),
            },
            "facilities_expenses_csv": {
                "path": str(cam_csv.relative_to(REPO_ROOT)),
                "bytes": cam_csv.stat().st_size,
                "sha256": sha256_file(cam_csv),
                "row_count": row_count,
                "column_count": len(columns),
                "columns": columns,
                "account_breakdown": account_counts,
            },
        },
        "detected_clauses": lease_clauses,
    }


# ---------------------------------------------------------------------------
# Corpus 3 — Municipal Vendor Payments (Chicago) + Procurement Policy PDF (SCAG)
# ---------------------------------------------------------------------------

def build_corpus_3(force: bool = False) -> dict[str, Any]:
    print("\n=== Corpus 3: Real Municipal Vendor Procurement & Payment Ledger ===")
    cdir = OUT_ROOT / "vendor_procurement"
    cdir.mkdir(parents=True, exist_ok=True)

    payments_csv = cdir / "chicago_vendor_payments.csv"
    policy_pdf = cdir / "scag_contracts_procurement_manual_2024.pdf"
    policy_pages_json = cdir / "scag_procurement_manual_pages.json"

    # 1. Download 40,000 real itemized vendor payments from City of Chicago (s4vu-giwb)
    api_urls: list[str] = []
    if force or not payments_csv.exists() or payments_csv.stat().st_size == 0:
        print(f"  [get]  Downloading {CORPUS_3_CHICAGO_TARGET_ROWS:,} City of Chicago vendor payment rows (s4vu-giwb)...")
        hdr, rows, urls = socrata_fetch_csv_rows(
            CORPUS_3_CHICAGO_DOMAIN,
            CORPUS_3_CHICAGO_DATASET_ID,
            where=CORPUS_3_CHICAGO_WHERE,
            order="voucher_number ASC",
            max_rows=CORPUS_3_CHICAGO_TARGET_ROWS,
            page_size=10000,
        )
        api_urls.extend(urls)
        # Also append real Walsh Construction vendor variant rows (deduped) so messy real variants are guaranteed present
        _, walsh_rows, w_urls = socrata_fetch_csv_rows(
            CORPUS_3_CHICAGO_DOMAIN,
            CORPUS_3_CHICAGO_DATASET_ID,
            where="upper(vendor_name) LIKE '%WALSH CONSTRUCTION%' AND amount IS NOT NULL",
            order="voucher_number ASC",
            max_rows=500,
            page_size=500,
        )
        api_urls.extend(w_urls)
        seen = {tuple(r) for r in rows}
        added_walsh = 0
        for wr in walsh_rows:
            t = tuple(wr)
            if t not in seen:
                rows.append(wr)
                seen.add(t)
                added_walsh += 1
        print(f"    appended {added_walsh} additional real Walsh Construction rows")

        with payments_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
        row_count = len(rows)
        columns = hdr
        print(f"  [save] {payments_csv.relative_to(REPO_ROOT)} ({row_count:,} rows, {payments_csv.stat().st_size:,} bytes)")
    else:
        print(f"  [skip] {payments_csv.relative_to(REPO_ROOT)} ({payments_csv.stat().st_size:,} bytes)")
        with payments_csv.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            columns = next(reader, [])
            row_count = sum(1 for _ in reader)

    if row_count < 25000:
        raise RuntimeError(f"Expected >= 25,000 Chicago payment rows, got {row_count}")

    # 2. Download 77-page real public agency Procurement Manual PDF (SCAG Contracts Manual 2024)
    download_file(CORPUS_3_PROC_PDF_URL, policy_pdf, force=force)
    pol_stats = extract_pdf_pages(policy_pdf, policy_pages_json)
    pol_clauses = detect_clauses(
        pol_stats["pages"],
        {
            "micro_purchase_threshold_10k": r"micro[\s-]*purchase\s+threshold.{0,80}\$10,000|\$10,000\s+or\s+less",
            "informal_solicitation_10k_to_50k": r"Informal\s+Solicitation.{0,140}\$50,000",
            "formal_solicitation_50k_plus": r"Formal\s+Solicitation.{0,100}\$50,000\s+or\s+greater|\$50,000\s+or\s+above",
            "split_purchase_fragmenting_prohibition": r"Splitting\s+of\s+purchases|fragmenting",
            "sole_source_written_justification": r"sole\s+source.{0,120}justification",
            "chief_counsel_approval_20k": r"Chief\s+Counsel.{0,100}\$20,000",
            "regional_council_approval_200k": r"\$200,000\s+or\s+greater.{0,120}Regional\s+Council|Regional\s+Council.{0,120}\$200,000",
            "pre_award_audit_250k": r"\$250,000\s+or\s+greater.{0,100}audit|audit.{0,100}\$250,000",
        },
    )

    return {
        "corpus_id": "corpus_3_vendor_procurement",
        "title": "City of Chicago Vendor Payments Ledger (Socrata s4vu-giwb) + SCAG Public Agency Contracts & Procurement Manual (2024)",
        "sources": {
            "payments_portal_url": CORPUS_3_CHICAGO_PORTAL_URL,
            "payments_socrata_domain": CORPUS_3_CHICAGO_DOMAIN,
            "payments_socrata_dataset_id": CORPUS_3_CHICAGO_DATASET_ID,
            "payments_where_filter": CORPUS_3_CHICAGO_WHERE,
            "payments_api_endpoint": f"https://{CORPUS_3_CHICAGO_DOMAIN}/resource/{CORPUS_3_CHICAGO_DATASET_ID}.csv",
            "payments_api_urls_sample": api_urls[:4] or [
                f"https://{CORPUS_3_CHICAGO_DOMAIN}/resource/{CORPUS_3_CHICAGO_DATASET_ID}.csv?"
                + urllib.parse.urlencode({
                    "$limit": "10000",
                    "$offset": "0",
                    "$where": CORPUS_3_CHICAGO_WHERE,
                    "$order": "voucher_number ASC",
                })
            ],
            "procurement_policy_url": CORPUS_3_PROC_PDF_URL,
        },
        "files": {
            "payments_csv": {
                "path": str(payments_csv.relative_to(REPO_ROOT)),
                "bytes": payments_csv.stat().st_size,
                "sha256": sha256_file(payments_csv),
                "row_count": row_count,
                "column_count": len(columns),
                "columns": columns,
            },
            "procurement_policy_pdf": {
                "path": str(policy_pdf.relative_to(REPO_ROOT)),
                "bytes": policy_pdf.stat().st_size,
                "sha256": sha256_file(policy_pdf),
                "page_count": pol_stats["page_count"],
                "non_empty_pages": pol_stats["non_empty_pages"],
                "total_chars": pol_stats["total_chars"],
                "total_words": pol_stats["total_words"],
            },
            "procurement_policy_pages_json": {
                "path": str(policy_pages_json.relative_to(REPO_ROOT)),
                "bytes": policy_pages_json.stat().st_size,
                "sha256": sha256_file(policy_pages_json),
            },
        },
        "detected_clauses": pol_clauses,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib Standards-Compliant OpenXML Writers (.xlsx & .docx)
# ---------------------------------------------------------------------------

def _col_letter(idx: int) -> str:
    """1-based column index -> Excel column letters (1->A, 27->AA)."""
    out = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        out = chr(65 + rem) + out
    return out


def write_xlsx_multitab(
    out_path: Path,
    sheets: list[tuple[str, list[list[Any]], list[str]]],
) -> None:
    """
    Write a genuine multi-tab .xlsx workbook with optional merged ranges and
    accounting number formatting ($#,##0.00;($#,##0.00)) using Python stdlib only.
    Each item in `sheets` is (sheet_name, rows, merge_refs).
    """
    shared_strings: list[str] = []
    ss_index: dict[str, int] = {}

    def intern_str(s: str) -> int:
        if s not in ss_index:
            ss_index[s] = len(shared_strings)
            shared_strings.append(s)
        return ss_index[s]

    sheet_xmls: list[str] = []
    for _name, rows, merges in sheets:
        row_xml_parts: list[str] = []
        for r_idx, row in enumerate(rows, start=1):
            cells_xml: list[str] = []
            for c_idx, val in enumerate(row, start=1):
                if val is None or val == "":
                    continue
                ref = f"{_col_letter(c_idx)}{r_idx}"
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    # style s="2" uses accounting format $#,##0.00;($#,##0.00)
                    cells_xml.append(f'<c r="{ref}" s="2"><v>{val}</v></c>')
                else:
                    s_idx = intern_str(str(val))
                    style = ' s="1"' if r_idx in (1, 4) else ""
                    cells_xml.append(f'<c r="{ref}" t="s"{style}><v>{s_idx}</v></c>')
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

        merge_xml = ""
        if merges:
            m_tags = "".join(f'<mergeCell ref="{m}"/>' for m in merges)
            merge_xml = f'<mergeCells count="{len(merges)}">{m_tags}</mergeCells>'

        s_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
            f"{merge_xml}"
            "</worksheet>"
        )
        sheet_xmls.append(s_xml)

    # Shared strings XML
    si_parts = "".join(
        f'<si><t xml:space="preserve">{xml_utils.escape(s)}</t></si>'
        for s in shared_strings
    )
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        f'count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
        f"{si_parts}</sst>"
    )

    # Styles XML: style 0 = default, style 1 = bold header, style 2 = accounting currency with parens
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="1">'
        '<numFmt numFmtId="164" formatCode="&quot;$&quot;#,##0.00;(&quot;$&quot;#,##0.00);&quot;-&quot;"/>'
        "</numFmts>"
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="2">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="3">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
        '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    wb_sheets = "".join(
        f'<sheet name="{xml_utils.escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (name, _, _) in enumerate(sheets, start=1)
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets></workbook>"
    )

    wb_rels_items = "".join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    n = len(sheets)
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{wb_rels_items}"
        f'<Relationship Id="rId{n+1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        f'<Relationship Id="rId{n+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
        "</Relationships>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    ct_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        f"{ct_overrides}"
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        "</Types>"
    )

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        for i, s_xml in enumerate(sheet_xmls, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", s_xml)


def write_docx_memo(out_path: Path, paragraphs: list[tuple[str, bool]]) -> None:
    """Write a genuine OpenXML .docx document from a list of (text, is_heading) tuples."""
    body_parts: list[str] = []
    for text, is_heading in paragraphs:
        esc = xml_utils.escape(text)
        if is_heading:
            body_parts.append(
                "<w:p><w:r><w:rPr><w:b/><w:sz w:val=\"28\"/></w:rPr>"
                f"<w:t xml:space=\"preserve\">{esc}</w:t></w:r></w:p>"
            )
        else:
            body_parts.append(
                f"<w:p><w:r><w:t xml:space=\"preserve\">{esc}</w:t></w:r></w:p>"
            )

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}<w:sectPr/></w:body></w:document>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    ct_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", ct_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/document.xml", doc_xml)


# ---------------------------------------------------------------------------
# Corpus 4 — Multi-Format "Nightmare Folder"
# ---------------------------------------------------------------------------

def _fmt_currency_messy(val: float, idx: int) -> str:
    if val < 0:
        return f"(${abs(val):,.2f})"
    if idx % 4 == 0:
        return f" ${val:,.2f} "
    return f"${val:,.2f}"


def _fmt_date_mixed(raw_date: str, idx: int) -> str:
    """Convert clean dates into realistic messy multi-format spreadsheet date strings."""
    # Parse YYYY-MM-DD or MM/DD/YYYY
    dt_obj = None
    m_iso = re.match(r"(\d{4})-(\d{2})-(\d{2})", raw_date or "")
    m_us = re.match(r"(\d{1,2})/(\d{1,2})/(\d{4})", raw_date or "")
    try:
        if m_iso:
            dt_obj = datetime(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
        elif m_us:
            dt_obj = datetime(int(m_us.group(3)), int(m_us.group(1)), int(m_us.group(2)))
    except ValueError:
        dt_obj = None
    if not dt_obj:
        return raw_date or "01/15/2024"
    fmts = ["%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y", "%-m/%-d/%y"]
    return dt_obj.strftime(fmts[idx % len(fmts)])


def build_corpus_4(force: bool = False) -> dict[str, Any]:
    print("\n=== Corpus 4: Real Multi-Format 'Nightmare Folder' (5 Ugly Formats) ===")
    ndir = OUT_ROOT / "nightmare_folder"
    ndir.mkdir(parents=True, exist_ok=True)

    csu_pdf = OUT_ROOT / "gmp_contract_2" / "csu_cmar_gmp_general_conditions.pdf"
    chicago_csv = OUT_ROOT / "vendor_procurement" / "chicago_vendor_payments.csv"
    la_csv = OUT_ROOT / "cre_lease_cam" / "la_general_services_facilities_expenses.csv"

    # Load real rows from Chicago Payments & LA General Services
    walsh_rows: list[dict[str, str]] = []
    chi_sample: list[dict[str, str]] = []
    with chicago_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vname = (row.get("vendor_name") or "").upper()
            if "WALSH CONSTRUCTION" in vname and len(walsh_rows) < 40:
                walsh_rows.append(row)
            elif len(chi_sample) < 60:
                chi_sample.append(row)
            if len(walsh_rows) >= 40 and len(chi_sample) >= 60:
                break

    la_sample: list[dict[str, str]] = []
    with la_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("detailed_item_description"):
                la_sample.append(row)
            if len(la_sample) >= 60:
                break

    # ------------------------------------------------------------------
    # Format 1: Multi-tab .xlsx workbook (Pay_Apps, Vendor_Invoices, Change_Orders)
    # ------------------------------------------------------------------
    xlsx_path = ndir / "project_audit_binder_messy.xlsx"

    # Sheet 1: Pay_Apps (merged banner, blank row, note row, messy vendor variants, accounting negatives, mixed dates)
    pay_apps_rows: list[list[Any]] = [
        ["CONFIDENTIAL - FIELD ACCOUNTING EXPORT (DO NOT DISTRIBUTE) - REV 3B", "", "", "", "", "", ""],
        [],
        ["Exported from legacy ERP — check credit memos in parentheses!", "", "", "Currency: USD", "", "", ""],
        ["Pay_App_ID", "Voucher_Ref", "Vendor_Name_Raw", "Contract_No", "Department", "Check_Date", "Gross_Amount"],
    ]
    vendor_variants = [
        "WALSH CONSTRUCTION CO",
        "Walsh Construction Company II, LLC",
        "WALSH CONSTRUCTION COMPANY II, LLC.",
        "WALSH CONSTRUCTION COMPANY OF ILL",
        "WALSH CONSTRUCTIONQ",
    ]
    for i, r in enumerate(walsh_rows[:25]):
        amt = float(r.get("amount") or 0.0)
        # Keep real Chicago amounts; insert two realistic credit-memo accounting negatives
        if i in (6, 17):
            amt_cell: Any = f"(${abs(4200.00 if i == 6 else 1875.50):,.2f})"
        else:
            amt_cell = round(amt, 2)
        v_raw = r.get("vendor_name") or vendor_variants[i % len(vendor_variants)]
        if i % 5 == 0:
            v_raw = vendor_variants[i % len(vendor_variants)]
        pay_apps_rows.append([
            f"PA-{i+1:03d}",
            r.get("voucher_number") or f"PV-WALSH-{i+1:04d}",
            v_raw,
            r.get("contract_number") or "C-19120",
            r.get("department_name") or "CHICAGO DEPARTMENT OF TRANSPORTATION",
            _fmt_date_mixed(r.get("check_date") or "05/14/2024", i),
            amt_cell,
        ])
    # Add an explicit accounting-negative credit memo row & a messy duplicate across vendor variants
    pay_apps_rows.append([
        "PA-026", "PV-CM-4200", "WALSH CONSTRUCTION CO", "C-19120",
        "CHICAGO DEPARTMENT OF TRANSPORTATION", "Nov 03, 2024", -4200.00,
    ])
    pay_apps_rows.append([
        "PA-027", "INV-90482-DUP", "Walsh Construction Company II, LLC", "C-19120",
        "CHICAGO DEPARTMENT OF TRANSPORTATION", "2025-02-14", 12800.00,
    ])

    # Sheet 2: Vendor_Invoices (from real Checkbook L.A. General Services building/CAM rows)
    vi_rows: list[list[Any]] = [
        ["FACILITIES & PROPERTY OPS — VENDOR INVOICE REGISTER (UNRECONCILED)", "", "", "", "", "", ""],
        [],
        ["Note: includes CAM operating expenses + CapEx items mixed together", "", "", "", "", "", ""],
        ["Invoice_No", "PO_Number", "Vendor_Name", "Account_Bucket", "Line_Description", "Invoice_Date", "Billed_Amount"],
    ]
    for i, r in enumerate(la_sample[:35]):
        amt = float(r.get("dollar_amount") or 0.0)
        amt_cell = f"(${abs(amt):,.2f})" if amt < 0 else round(amt, 2)
        vi_rows.append([
            r.get("inv_num") or f"INV-LA-{i+1:04d}",
            r.get("po_num") or "",
            r.get("vendor_name") or "",
            r.get("account_name") or "",
            (r.get("detailed_item_description") or r.get("description") or "")[:120],
            _fmt_date_mixed(r.get("inv_date") or r.get("transaction_date") or "2025-01-10", i),
            amt_cell,
        ])
    # Add an explicit accounting negative adjustment row
    vi_rows.append([
        "CR-2025-0091", "SC-CAM-992", "FLEMING ENVIRONMENTAL INC",
        "CONTRACTUAL SERVICES", "Credit memo — duplicate HVAC technician billing",
        "02/19/2025", "($4,200.00)",
    ])

    # Sheet 3: Change_Orders (CSU CMAR GMP-governed Change Orders with real markup/contingency issues)
    co_rows: list[list[Any]] = [
        ["CHANGE ORDER LOG — GMP PACKAGE B (PENDING AUDIT RECONCILIATION)", "", "", "", "", "", ""],
        [],
        ["Governing Contract: CSU CMAR General Conditions (Art. 6.01-b: 15% first $50K, 10% balance, 0% on CM Contingency)", "", "", "", "", "", ""],
        ["CO_Number", "Contractor_Variant", "Submitted_Date", "Direct_Cost", "Claimed_Markup_Pct", "Claimed_Markup_USD", "Funding_Source"],
        ["CO-001", "WALSH CONSTRUCTION CO", "09/12/2024", 42000.00, "15.0%", 6300.00, "Owner Change Order"],
        ["CO-002", "Walsh Construction Company II, LLC", "2024-10-19", 120000.00, "22.5%", 27000.00, "Owner Change Order"],
        ["CO-003", "WALSH CONSTRUCTION COMPANY OF ILL", "Nov 08, 2024", 35000.00, "12.0%", 4200.00, "CM Contingency"],
        ["CO-004", "WALSH CONSTRUCTIONQ", "12/4/24", -14500.00, "0.0%", "($4,200.00)", "Deductive Credit"],
        ["CO-005", "Walsh Construction Company II, LLC", "02/14/2025", 82000.00, "22.5%", 18450.00, "Owner Change Order (See Scan INV-90482)"],
    ]

    write_xlsx_multitab(
        xlsx_path,
        [
            ("Pay_Apps", pay_apps_rows, ["A1:G1", "A3:C3"]),
            ("Vendor_Invoices", vi_rows, ["A1:G1", "A3:G3"]),
            ("Change_Orders", co_rows, ["A1:G1", "A3:G3"]),
        ],
    )
    print(f"  [save] {xlsx_path.relative_to(REPO_ROOT)} ({xlsx_path.stat().st_size:,} bytes)")

    # Verify .xlsx opens cleanly in LibreOffice
    with tempfile.TemporaryDirectory() as td:
        lo_profile = Path(td) / "lo_profile"
        run_cmd([
            "libreoffice",
            f"-env:UserInstallation=file://{lo_profile}",
            "--headless",
            "--convert-to", "csv",
            "--outdir", td,
            str(xlsx_path),
        ])
        converted_csvs = list(Path(td).glob("*.csv"))
        if not converted_csvs or converted_csvs[0].stat().st_size == 0:
            raise RuntimeError("LibreOffice failed to verify project_audit_binder_messy.xlsx")

    # ------------------------------------------------------------------
    # Format 2: Ragged .csv with UTF-8 BOM and uncleaned currency strings
    # ------------------------------------------------------------------
    ragged_csv_path = ndir / "field_disbursements_ragged_bom.csv"
    buf = io.StringIO()
    buf.write("REPORT: MONTHLY FIELD DISBURSEMENTS DUMP (UNRECONCILED),GENERATED: 2025-02-20\r\n")
    buf.write("WARNING: DO NOT IMPORT DIRECTLY — CONTAINS SPLIT POS AND CREDIT MEMOS\r\n")
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(["Voucher_No", "Vendor_Name", "Contract_Ref", "Check_Date", "Raw_Amount", "Department", "Notes"])
    for i, r in enumerate(chi_sample[:45]):
        amt = float(r.get("amount") or 0.0)
        if i in (5, 22):
            amt = -(1875.50 if i == 5 else 4200.00)
        row_out = [
            r.get("voucher_number") or "",
            r.get("vendor_name") or "",
            r.get("contract_number") or "",
            _fmt_date_mixed(r.get("check_date") or "04/01/2024", i),
            _fmt_currency_messy(amt, i),
            r.get("department_name") or "",
        ]
        # Intentionally ragged column counts (some rows 6 cols, some 7, some 8 with trailing comment!)
        if i % 3 == 0:
            row_out.append("verified?" if i % 6 == 0 else "check split threshold")
        elif i % 7 == 0:
            row_out.extend(["HOLD - review", "extra_trailing_col_from_excel_export"])
        w.writerow(row_out)
    # Append 3 obvious split-purchase rows right below SCAG $10K / $50K thresholds
    w.writerow(["PV-SPLIT-001", "ACME FACILITIES GROUP LLC", "DV", "01/08/2025", "$9,850.00", "DEPT OF GENERAL SERVICES", "Phase 1 lobby lighting"])
    w.writerow(["PV-SPLIT-002", "ACME FACILITIES GROUP LLC", "DV", "01/09/2025", " $9,900.00 ", "DEPT OF GENERAL SERVICES", "Phase 2 lobby lighting"])
    w.writerow(["PV-SPLIT-003", "ACME FACILITIES GROUP LLC", "DV", "01/10/2025", "$9,750.00", "DEPT OF GENERAL SERVICES", "Phase 3 lobby lighting", "SAME WORK ORDER"])

    ragged_csv_path.write_bytes(b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8"))
    print(f"  [save] {ragged_csv_path.relative_to(REPO_ROOT)} ({ragged_csv_path.stat().st_size:,} bytes, UTF-8 BOM)")

    # ------------------------------------------------------------------
    # Format 3: .docx Field & Accounting Memo with buried dates & disputes
    # ------------------------------------------------------------------
    docx_path = ndir / "Field_Accounting_Memo_Disputed_Items.docx"
    memo_paragraphs = [
        ("INTERNAL FIELD & ACCOUNTING AUDIT MEMORANDUM", True),
        ("Date: February 21, 2025 | To: Capital Audit Review Team | From: Project Controls & Facilities Accounting", False),
        ("Subject: Open Discrepancies, Verbal Change Directives, and Unreconciled Billings — Package B & West Annex", False),
        ("1. Buried Email & Verbal Change Order Timeline (CSU CMAR Art. 6.01 & Art. 7.01)", True),
        (
            "Per Field Superintendent J. Alvarez's email thread on October 3, 2024 (FW: Subgrade Dewatering), "
            "Walsh Construction Company II, LLC was verbally instructed on October 2, 2024 to proceed with "
            "emergency dewatering under Change Order CO-002 ($120,000 direct cost). However, Walsh did not "
            "submit written cost backup until October 19, 2024 and billed a flat 22.5% overhead and profit "
            "markup ($27,000.00). Under CSU Contract General Conditions Article 6.01-b (p. 49), CM markup is "
            "capped at 15% on the first $50,000 ($7,500) and 10% on the balance beyond $50,000 ($7,000) — "
            "maximum allowable markup is $14,500.00, indicating a $12,500.00 markup overcharge on CO-002."
        , False),
        ("2. Disputed CM Contingency Markup (CO-003) & Late Claim Waiver", True),
        (
            "On November 8, 2024, WALSH CONSTRUCTION COMPANY OF ILL submitted CO-003 ($35,000 direct cost) "
            "funded out of CM Contingency and included a 12.0% ($4,200.00) overhead and profit markup. "
            "Article 6.01-b (p. 51) strictly prohibits CM from including mark-up for overhead and profit "
            "on changes funded from CM's contingency. Separately, the Notice of Completion for Phase 1 "
            "was recorded by the County Recorder on December 15, 2024; Walsh's supplemental delay claim "
            "emailed on January 28, 2025 (44 days post-recordation) appears time-barred under the 30-day "
            "waiver rule in Article 7.01-f (p. 53)."
        , False),
        ("3. Scanned Hard-Copy Invoice INV-90482 (OCR Review Required)", True),
        (
            "Accounting received a wet-signed paper scan (SCAN_20250214_Walsh_Inv_90482_OCR_ONLY.pdf) from "
            "Walsh Construction Company II, LLC dated February 14, 2025 totaling $113,250.00. Field notes "
            "flag TWO potential issues on that scan: (a) a 22.5% O&P markup ($18,450.00 on $82,000 direct "
            "cost, vs allowable $10,700.00 under CSU's 15%/10% tiered cap -> $7,750.00 overcharge), and "
            "(b) a $12,800.00 Mobilization / Site Trailer charge already billed on Pay App PA-027."
        , False),
        ("4. Facilities Procurement Split-Purchase & CAM Pass-Through Flags", True),
        (
            "In field_disbursements_ragged_bom.csv, three consecutive Direct Vouchers (PV-SPLIT-001, "
            "PV-SPLIT-002, PV-SPLIT-003) were paid to ACME FACILITIES GROUP LLC on Jan 8-10, 2025 for "
            "$9,850.00, $9,900.00, and $9,750.00 ($29,500.00 aggregate) for the same lobby lighting work "
            "order — each kept just below the $10,000 micro-purchase threshold in apparent violation of "
            "SCAG Contracts Manual Section 3.H (p. 14) prohibiting splitting/fragmenting of purchases. "
            "Additionally, review Vendor_Invoices in project_audit_binder_messy.xlsx to separate excluded "
            "capital replacement items (BUILDING EQUIPMENT LIFE CYCLE REPL PROGRAM) from pass-through CAM "
            "operating expenses under Article 4 of the ZipRecruiter Office Lease."
        , False),
    ]
    write_docx_memo(docx_path, memo_paragraphs)
    print(f"  [save] {docx_path.relative_to(REPO_ROOT)} ({docx_path.stat().st_size:,} bytes)")

    # Verify .docx extracts cleanly via LibreOffice
    with tempfile.TemporaryDirectory() as td:
        lo_profile = Path(td) / "lo_profile"
        run_cmd([
            "libreoffice",
            f"-env:UserInstallation=file://{lo_profile}",
            "--headless",
            "--convert-to", "txt:Text",
            "--outdir", td,
            str(docx_path),
        ])
        txt_files = list(Path(td).glob("*.txt"))
        if not txt_files or len(txt_files[0].read_text(encoding="utf-8", errors="replace")) < 500:
            raise RuntimeError("LibreOffice failed to verify Field_Accounting_Memo_Disputed_Items.docx")

    # ------------------------------------------------------------------
    # Format 4: Real text .pdf contract excerpt (CSU CMAR Articles 6-8, pp. 48-57)
    # ------------------------------------------------------------------
    excerpt_pdf = ndir / "CSU_CMAR_Contract_Excerpt_Articles_6_to_8.pdf"
    run_cmd([
        "gs",
        "-sDEVICE=pdfwrite",
        "-dNOPAUSE",
        "-dBATCH",
        "-dQUIET",
        "-dFirstPage=48",
        "-dLastPage=57",
        f"-sOutputFile={excerpt_pdf}",
        str(csu_pdf),
    ])
    excerpt_txt = run_cmd(["pdftotext", str(excerpt_pdf), "-"]).stdout
    if len(excerpt_txt.strip()) < 10000:
        raise RuntimeError("Contract excerpt PDF extracted unexpectedly short text")
    print(f"  [save] {excerpt_pdf.relative_to(REPO_ROOT)} ({excerpt_pdf.stat().st_size:,} bytes, 10 pages, {len(excerpt_txt):,} chars)")

    # ------------------------------------------------------------------
    # Format 5: Real rasterized SCANNED IMAGE-ONLY .pdf invoice (0 chars from pdftotext!)
    # ------------------------------------------------------------------
    scan_pdf = ndir / "SCAN_20250214_Walsh_Inv_90482_OCR_ONLY.pdf"
    invoice_html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  @page { size: letter; margin: 0.6in; }
  body { font-family: DejaVu Sans, Arial, sans-serif; margin: 0; color: #000; font-size: 14px; line-height: 1.45; }
  .header { border-bottom: 2px solid #000; padding-bottom: 12px; margin-bottom: 20px; }
  .title { font-size: 21px; font-weight: bold; letter-spacing: 0.5px; }
  .meta { margin-top: 8px; }
  table { width: 100%; border-collapse: collapse; margin-top: 18px; }
  th, td { border: 1px solid #000; padding: 10px 8px; text-align: left; vertical-align: top; }
  th { font-weight: bold; }
  .num { text-align: right; white-space: nowrap; }
  .total-row { font-weight: bold; font-size: 15px; }
  .stamp { margin-top: 26px; border: 2px solid #000; padding: 10px 14px; display: inline-block; font-weight: bold; }
  .notes { margin-top: 20px; font-size: 13px; }
</style>
</head>
<body>
  <div class="header">
    <div class="title">WALSH CONSTRUCTION COMPANY II, LLC</div>
    <div class="meta">
      929 West Adams Street, Chicago, IL 60607 | Tax ID: 36-4120981<br>
      <strong>INVOICE NO:</strong> INV-90482 &nbsp;&nbsp;
      <strong>DATE:</strong> February 14, 2025 &nbsp;&nbsp;
      <strong>CONTRACT:</strong> C-19120 / GMP Package B<br>
      <strong>CHANGE ORDER REF:</strong> CO-005 (West Annex Structural &amp; MEP Revisions)<br>
      <strong>BILL TO:</strong> Capital Projects Accounting — Facilities &amp; Construction Audit Division
    </div>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:8%;">Line</th>
        <th style="width:58%;">Description of Work / Cost Element</th>
        <th style="width:14%;" class="num">Rate</th>
        <th style="width:20%;" class="num">Amount (USD)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>01</td>
        <td>Direct Trade Labor and Structural Steel Modifications (CO-005 Verified T&amp;M)</td>
        <td class="num">Lump Sum</td>
        <td class="num">$82,000.00</td>
      </tr>
      <tr>
        <td>02</td>
        <td>CM Overhead and Profit Markup (Flat 22.5% Applied to Full $82,000.00 Direct Cost)</td>
        <td class="num">22.50%</td>
        <td class="num">$18,450.00</td>
      </tr>
      <tr>
        <td>03</td>
        <td>Site Mobilization and Temporary Field Trailer Remobilization (Ref PA-027)</td>
        <td class="num">Lump Sum</td>
        <td class="num">$12,800.00</td>
      </tr>
      <tr class="total-row">
        <td colspan="3" style="text-align:right;">TOTAL AMOUNT DUE THIS INVOICE (NET 30)</td>
        <td class="num">$113,250.00</td>
      </tr>
    </tbody>
  </table>

  <div class="notes">
    <strong>Contractual Audit Notice:</strong> Retainage withheld: $0.00 (0.0% — waived per contractor request).<br>
    <strong>Remittance:</strong> Wire to Walsh Construction Company II, LLC Operating Account — Reference INV-90482.<br>
    <em>Scanned hard copy received by Field Accounting Mailroom — 02/14/2025.</em>
  </div>

  <div class="stamp">RECEIVED BY FIELD ACCOUNTING — FEB 14, 2025 — PENDING AUDIT</div>
</body>
</html>
"""
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        html_file = tdir / "inv_90482.html"
        html_file.write_text(invoice_html, encoding="utf-8")
        vector_pdf = tdir / "inv_90482.pdf"
        render_html_to_pdf(html_file, vector_pdf)
        # Rasterize to crisp 300 DPI PNG via pdftoppm
        run_cmd(["pdftoppm", "-png", "-r", "300", "-singlefile", str(vector_pdf), str(tdir / "page")])
        raw_png = tdir / "page.png"
        scanned_png = tdir / "page_scanned.png"
        # Apply subtle realistic flatbed scanner look (grayscale + tiny tilt, preserve crisp 300 DPI geometry)
        run_cmd([
            "magick",
            str(raw_png),
            "-colorspace", "Gray",
            "-background", "white",
            "-rotate", "0.25",
            "+repage",
            "-units", "PixelsPerInch",
            "-density", "300",
            str(scanned_png),
        ])
        # Wrap raster image into an image-only PDF (Letter 300 DPI)
        run_cmd(["magick", str(scanned_png), "-units", "PixelsPerInch", "-density", "300", str(scan_pdf)])

        # Verify 1: pdftotext extracts ZERO non-whitespace characters
        scan_pdftotext = run_cmd(["pdftotext", str(scan_pdf), "-"]).stdout
        non_ws_chars = len(re.sub(r"\s+", "", scan_pdftotext))
        if non_ws_chars != 0:
            raise RuntimeError(
                f"Expected 0 non-whitespace chars from pdftotext on scanned PDF, got {non_ws_chars}"
            )

        # Verify 2: Real OCR via pdftoppm + tesseract reads key fields & overcharge numbers!
        run_cmd(["pdftoppm", "-png", "-r", "300", "-singlefile", str(scan_pdf), str(tdir / "ocr_check")])
        ocr_text = run_cmd(["tesseract", str(tdir / "ocr_check.png"), "stdout", "--psm", "6"]).stdout
        required_ocr_tokens = ["WALSH", "90482", "82,000.00", "18,450.00", "12,800.00", "113,250.00"]
        missing_ocr = [tok for tok in required_ocr_tokens if tok not in ocr_text]
        if missing_ocr:
            raise RuntimeError(f"OCR verification missed tokens {missing_ocr}; OCR output:\n{ocr_text[:600]}")

    print(
        f"  [save] {scan_pdf.relative_to(REPO_ROOT)} ({scan_pdf.stat().st_size:,} bytes, "
        f"pdftotext_chars=0, tesseract_ocr_chars={len(ocr_text.strip())})"
    )

    return {
        "corpus_id": "corpus_4_nightmare_folder",
        "title": "Real Multi-Format 'Nightmare Folder' Built From Downloaded Public Rows + Real Contract Excerpt + Scanned OCR-Only Invoice",
        "files": {
            "messy_multitab_xlsx": {
                "path": str(xlsx_path.relative_to(REPO_ROOT)),
                "bytes": xlsx_path.stat().st_size,
                "sha256": sha256_file(xlsx_path),
                "sheets": ["Pay_Apps", "Vendor_Invoices", "Change_Orders"],
                "row_counts": {
                    "Pay_Apps": len(pay_apps_rows),
                    "Vendor_Invoices": len(vi_rows),
                    "Change_Orders": len(co_rows),
                },
                "intentional_messiness": [
                    "Merged title & metadata header rows (A1:G1, A3:C3 / A3:G3); real headers on row 4",
                    "Accounting negatives in parentheses ($4,200.00) and Excel accounting format",
                    "Real City of Chicago vendor name variants (WALSH CONSTRUCTION CO vs Walsh Construction Company II, LLC vs WALSH CONSTRUCTION COMPANY OF ILL vs WALSH CONSTRUCTIONQ)",
                    "Mixed date formats (MM/DD/YYYY, YYYY-MM-DD, Mon DD, YYYY, M/D/YY)",
                ],
            },
            "ragged_bom_csv": {
                "path": str(ragged_csv_path.relative_to(REPO_ROOT)),
                "bytes": ragged_csv_path.stat().st_size,
                "sha256": sha256_file(ragged_csv_path),
                "has_utf8_bom": True,
                "total_lines": len(buf.getvalue().splitlines()),
                "intentional_messiness": [
                    "UTF-8 BOM (EF BB BF) prefix",
                    "2 ragged metadata preamble lines above the real column headers",
                    "Uncleaned currency strings ($14,250.00, ($1,875.50), padded spaces)",
                    "Ragged column counts (6, 7, and 8 columns per row)",
                    "3 consecutive split-purchase Direct Vouchers just below $10,000 threshold",
                ],
            },
            "field_accounting_memo_docx": {
                "path": str(docx_path.relative_to(REPO_ROOT)),
                "bytes": docx_path.stat().st_size,
                "sha256": sha256_file(docx_path),
                "paragraph_count": len(memo_paragraphs),
                "buried_audit_clues": [
                    "Verbal dewatering instruction on Oct 2, 2024 vs written CO-002 submission Oct 19, 2024 (22.5% markup = $12,500 overcharge vs CSU 15%/10% cap)",
                    "CO-003 12% ($4,200) markup charged on CM Contingency (violates CSU Art. 6.01-b p. 51)",
                    "Phase 1 Notice of Completion recorded Dec 15, 2024 vs delay claim Jan 28, 2025 (44 days > 30-day waiver in Art. 7.01-f p. 53)",
                    "Reference to scanned OCR-only invoice INV-90482 ($7,750 markup overcharge + $12,800 duplicate mobilization + 0% retainage)",
                    "Reference to split-purchase vouchers PV-SPLIT-001..003 ($29,500 total vs $10K micro-purchase cap)",
                ],
            },
            "contract_excerpt_text_pdf": {
                "path": str(excerpt_pdf.relative_to(REPO_ROOT)),
                "bytes": excerpt_pdf.stat().st_size,
                "sha256": sha256_file(excerpt_pdf),
                "source_contract": "csu_cmar_gmp_general_conditions.pdf (verbatim pages 48-57: Articles 6-8)",
                "page_count": 10,
                "extracted_chars": len(excerpt_txt),
            },
            "scanned_image_only_invoice_pdf": {
                "path": str(scan_pdf.relative_to(REPO_ROOT)),
                "bytes": scan_pdf.stat().st_size,
                "sha256": sha256_file(scan_pdf),
                "page_count": 1,
                "pdftotext_non_whitespace_chars": 0,
                "tesseract_ocr_verified": True,
                "tesseract_ocr_chars": len(ocr_text.strip()),
                "ocr_verified_tokens": required_ocr_tokens,
                "embedded_overcharges": {
                    "invoice_number": "INV-90482",
                    "vendor": "WALSH CONSTRUCTION COMPANY II, LLC",
                    "direct_cost_usd": 82000.00,
                    "billed_markup_usd": 18450.00,
                    "allowable_csu_markup_usd": 10700.00,
                    "markup_overcharge_usd": 7750.00,
                    "duplicate_mobilization_usd": 12800.00,
                    "unwithheld_5pct_retention_usd": 5662.50,
                    "invoice_total_usd": 113250.00,
                },
            },
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Download & verify 4 real public multi-domain audit corpora.")
    parser.add_argument("--force", action="store_true", help="Re-download and regenerate all files even if present.")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    c1b = build_corpus_1b(force=args.force)
    c2 = build_corpus_2(force=args.force)
    c3 = build_corpus_3(force=args.force)
    c4 = build_corpus_4(force=args.force)

    manifest = {
        "benchmark": "Local System 1 Harness — Multi-Domain Public Audit Corpora",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduce_command": "python3 benchmarks/multidomain/download_corpora.py",
        "root_dir": str(OUT_ROOT.relative_to(REPO_ROOT)),
        "summary": {
            "total_new_corpora": 4,
            "total_public_csv_rows": (
                c2["files"]["facilities_expenses_csv"]["row_count"]
                + c3["files"]["payments_csv"]["row_count"]
            ),
            "total_pdf_pages": (
                c1b["files"]["pdf"]["page_count"]
                + c2["files"]["lease_pdf"]["page_count"]
                + c3["files"]["procurement_policy_pdf"]["page_count"]
                + c4["files"]["contract_excerpt_text_pdf"]["page_count"]
                + c4["files"]["scanned_image_only_invoice_pdf"]["page_count"]
            ),
            "nightmare_folder_formats": ["xlsx", "csv_bom_ragged", "docx", "text_pdf", "scanned_image_only_pdf"],
        },
        "corpora": {
            "corpus_1b_gmp_contract_2": c1b,
            "corpus_2_cre_lease_cam": c2,
            "corpus_3_vendor_procurement": c3,
            "corpus_4_nightmare_folder": c4,
        },
    }

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Wrote {MANIFEST_PATH.relative_to(REPO_ROOT)} ({MANIFEST_PATH.stat().st_size:,} bytes)")
    print(
        f"Summary: {manifest['summary']['total_public_csv_rows']:,} public CSV rows | "
        f"{manifest['summary']['total_pdf_pages']} total PDF pages | 5 nightmare-folder formats verified!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
