#!/usr/bin/env python3
"""
Download real, messy public construction datasets (~133,000+ rows) and a real
public 110-page GMP/CMAR construction contract PDF for the Construction GMP benchmark.

Zero logins, zero CAPTCHAs, zero third-party Python dependencies (uses Python 3
stdlib + poppler `pdftotext`/`pdfinfo`).

Usage:
    python3 benchmarks/construction_gmp/download_data.py [--force]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
USER_AGENT = "LocalSystem1Harness-Construction GMP/1.0 (+https://github.com/local-system1-harness)"

SOCRATA_DATASETS = [
    {
        "name": "txdot_construction_line_items",
        "filename": "txdot_construction_line_items.csv",
        "table": "txdot_construction_line_items",
        "domain": "data.texas.gov",
        "dataset_id": "de7b-7dna",
        "title": "TxDOT Highway Construction Bid Tabulations (Contractor Line Items)",
        "portal_url": "https://data.texas.gov/dataset/Bid-Tabulations/de7b-7dna",
        "where": "bid_rank_sequence_number != 'EE'",
        "order": "project_actual_let_date DESC, project_id ASC, bid_item_sequence_number ASC",
        "max_rows": 60000,
        "page_size": 20000,
        "indexes": [
            ("idx_txdot_vendor", ["vendor_name"]),
            ("idx_txdot_project", ["project_id", "controlling_project_id_ccsj"]),
            ("idx_txdot_let_date", ["project_actual_let_date"]),
            ("idx_txdot_bid_code", ["bid_code"]),
        ],
    },
    {
        "name": "chicago_construction_contracts_revisions",
        "filename": "chicago_construction_contracts_revisions.csv",
        "table": "chicago_construction_contracts_revisions",
        "domain": "data.cityofchicago.org",
        "dataset_id": "rsxa-ify5",
        "title": "City of Chicago Public Construction, Engineering & Contract Revisions",
        "portal_url": "https://data.cityofchicago.org/Administration-Finance/Contracts/rsxa-ify5",
        "where": (
            "upper(contract_type) like '%CONSTRUCTION%' "
            "OR upper(contract_type) like '%ARCH/ENGINEERING%' "
            "OR upper(contract_type) like '%WORK SERV%' "
            "OR upper(contract_type) like '%MODIFICATION%' "
            "OR upper(contract_type) like '%TIME EXTENSION%'"
        ),
        "order": "approval_date DESC, purchase_order_contract_number ASC, revision_number ASC",
        "max_rows": 50000,
        "page_size": 20000,
        "indexes": [
            ("idx_chi_vendor", ["vendor_name"]),
            ("idx_chi_contract", ["purchase_order_contract_number", "revision_number"]),
            ("idx_chi_type", ["contract_type"]),
            ("idx_chi_date", ["approval_date"]),
        ],
    },
    {
        "name": "nyc_sca_change_orders",
        "filename": "nyc_sca_change_orders.csv",
        "table": "nyc_sca_change_orders",
        "domain": "data.cityofnewyork.us",
        "dataset_id": "gzvm-na49",
        "title": "NYC School Construction Authority Contractor/Sub Change Order Report",
        "portal_url": "https://data.cityofnewyork.us/Education/Contractor-Sub-Contractor-Change-Order-Report/gzvm-na49",
        "where": None,
        "order": "change_order_document_date DESC, change_order_project_sca_contract_identifier ASC",
        "max_rows": 50000,
        "page_size": 20000,
        "indexes": [
            ("idx_sca_contract", ["change_order_project_sca_contract_identifier"]),
            ("idx_sca_project", ["change_order_project_identifier"]),
            ("idx_sca_vendor", ["change_order_project_to_vendor_"]),
            ("idx_sca_date", ["change_order_document_date"]),
        ],
    },
    {
        "name": "nyc_hpd_construction_omo",
        "filename": "nyc_hpd_construction_omo.csv",
        "table": "nyc_hpd_construction_omo",
        "domain": "data.cityofnewyork.us",
        "dataset_id": "mdbu-nrqn",
        "title": "NYC HPD Open Market Order (OMO) Emergency Construction & Repair Charges",
        "portal_url": "https://data.cityofnewyork.us/Housing-Development/Open-Market-Order-OMO-Charges/mdbu-nrqn",
        "where": "omodescription IS NOT NULL AND omoawardamount > 0",
        "order": "omoawarddate DESC, omoid ASC",
        "max_rows": 25000,
        "page_size": 12500,
        "indexes": [
            ("idx_omo_num", ["omonumber"]),
            ("idx_omo_worktype", ["worktypegeneral"]),
            ("idx_omo_bldg", ["buildingid", "boro"]),
            ("idx_omo_date", ["omoawarddate"]),
        ],
    },
]

CONTRACT_SPEC = {
    "filename": "texas_tech_ugsc_gmp_contract.pdf",
    "pages_json": "contract_pages.json",
    "title": "Texas Tech University System Uniform General & Supplementary Conditions (UGSC, Rev. 11/30/2022)",
    "url": "https://msutexas.edu/purchasing/_assets/files/purchasing-general/2010-ugc-sugc-revised-2022.11.30.pdf",
    "institution": "Texas Tech University System / Midwestern State University (Public University)",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get_bytes(url: str, timeout: int = 90, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt < retries:
                wait = 2 * attempt
                print(f"  [retry {attempt}/{retries}] {exc} — sleeping {wait}s", flush=True)
                time.sleep(wait)
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def build_socrata_csv_url(spec: dict[str, Any], limit: int, offset: int) -> str:
    params: dict[str, str] = {
        "$limit": str(limit),
        "$offset": str(offset),
    }
    if spec.get("where"):
        params["$where"] = spec["where"]
    if spec.get("order"):
        params["$order"] = spec["order"]
    qs = urllib.parse.urlencode(params)
    return f"https://{spec['domain']}/resource/{spec['dataset_id']}.csv?{qs}"


def download_socrata_csv(spec: dict[str, Any], out_path: Path, force: bool = False) -> dict[str, Any]:
    base_api_url = build_socrata_csv_url(spec, limit=spec["max_rows"], offset=0)
    if out_path.exists() and not force and out_path.stat().st_size > 0:
        print(f"[skip] {out_path.name} already exists ({out_path.stat().st_size:,} bytes)")
    else:
        print(f"[download] {spec['title']} -> {out_path.name}", flush=True)
        tmp_path = out_path.with_suffix(".csv.tmp")
        max_rows = int(spec["max_rows"])
        page_size = int(spec["page_size"])
        offset = 0
        total_written = 0
        header: list[str] | None = None

        with tmp_path.open("w", encoding="utf-8", newline="") as out_f:
            writer: csv.writer | None = None
            while total_written < max_rows:
                batch_limit = min(page_size, max_rows - total_written)
                url = build_socrata_csv_url(spec, limit=batch_limit, offset=offset)
                raw = http_get_bytes(url, timeout=120)
                text = raw.decode("utf-8-sig", errors="replace")
                reader = csv.reader(io.StringIO(text))
                batch_header = next(reader, None)
                if not batch_header:
                    break
                if header is None:
                    header = batch_header
                    writer = csv.writer(out_f)
                    writer.writerow(header)
                elif batch_header != header:
                    raise RuntimeError(f"Header mismatch on {spec['name']} at offset {offset}")

                batch_count = 0
                assert writer is not None
                for row in reader:
                    if not row:
                        continue
                    writer.writerow(row)
                    batch_count += 1
                total_written += batch_count
                print(
                    f"  offset={offset:,} fetched={batch_count:,} cumulative={total_written:,}",
                    flush=True,
                )
                if batch_count < batch_limit:
                    break
                offset += batch_count

        tmp_path.replace(out_path)

    # Inspect resulting CSV
    row_count = 0
    columns: list[str] = []
    sample_rows: list[dict[str, str]] = []
    with out_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        for row in reader:
            row_count += 1
            if len(sample_rows) < 3:
                sample_rows.append({k: (v[:120] if isinstance(v, str) else "") for k, v in row.items()})

    return {
        "name": spec["name"],
        "table": spec["table"],
        "title": spec["title"],
        "path": str(out_path.resolve()),
        "portal_url": spec["portal_url"],
        "source_api_url": base_api_url,
        "socrata_domain": spec["domain"],
        "socrata_dataset_id": spec["dataset_id"],
        "where_filter": spec.get("where"),
        "order_by": spec.get("order"),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "sample_rows_preview": sample_rows,
    }


def build_sqlite_db(dataset_metas: list[dict[str, Any]], sqlite_path: Path) -> dict[str, Any]:
    print(f"[sqlite] Building {sqlite_path.name} ...", flush=True)
    tmp_db = sqlite_path.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA journal_mode = MEMORY;")

    spec_by_name = {s["name"]: s for s in SOCRATA_DATASETS}
    table_counts: dict[str, int] = {}

    for meta in dataset_metas:
        table = meta["table"]
        csv_path = Path(meta["path"])
        spec = spec_by_name[meta["name"]]
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            cols = next(reader)
            col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
            conn.execute(f'CREATE TABLE "{table}" ({col_defs});')
            placeholders = ", ".join("?" for _ in cols)
            insert_sql = f'INSERT INTO "{table}" VALUES ({placeholders});'
            batch: list[list[str]] = []
            inserted = 0
            for row in reader:
                if len(row) < len(cols):
                    row = row + [""] * (len(cols) - len(row))
                elif len(row) > len(cols):
                    row = row[: len(cols)]
                batch.append(row)
                if len(batch) >= 5000:
                    conn.executemany(insert_sql, batch)
                    inserted += len(batch)
                    batch.clear()
            if batch:
                conn.executemany(insert_sql, batch)
                inserted += len(batch)
            conn.commit()
            table_counts[table] = inserted

            for idx_name, idx_cols in spec.get("indexes", []):
                valid_cols = [c for c in idx_cols if c in cols]
                if valid_cols:
                    cols_sql = ", ".join(f'"{c}"' for c in valid_cols)
                    conn.execute(f'CREATE INDEX "{idx_name}" ON "{table}" ({cols_sql});')
            conn.commit()
            print(f"  loaded table {table}: {inserted:,} rows", flush=True)

    conn.execute("ANALYZE;")
    conn.commit()
    conn.close()
    tmp_db.replace(sqlite_path)

    return {
        "path": str(sqlite_path.resolve()),
        "bytes": sqlite_path.stat().st_size,
        "sha256": sha256_file(sqlite_path),
        "tables": table_counts,
        "total_rows": sum(table_counts.values()),
    }


def download_contract_pdf(out_path: Path, force: bool = False) -> Path:
    if out_path.exists() and not force and out_path.stat().st_size > 10000:
        print(f"[skip] {out_path.name} already exists ({out_path.stat().st_size:,} bytes)")
        return out_path
    print(f"[download] Contract PDF: {CONTRACT_SPEC['url']} -> {out_path.name}", flush=True)
    data = http_get_bytes(CONTRACT_SPEC["url"], timeout=60)
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"Downloaded file from {CONTRACT_SPEC['url']} is not a PDF")
    tmp_path = out_path.with_suffix(".pdf.tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(out_path)
    return out_path


def normalize_layout_page(raw_page: str) -> str:
    """Clean `pdftotext -layout` output while keeping section numbers aligned with text."""
    out_lines: list[str] = []
    prev_blank = False
    for line in raw_page.splitlines():
        cleaned = re.sub(r"[ \t]{2,}", " ", line.strip())
        if not cleaned:
            if not prev_blank and out_lines:
                out_lines.append("")
            prev_blank = True
        else:
            out_lines.append(cleaned)
            prev_blank = False
    while out_lines and out_lines[-1] == "":
        out_lines.pop()
    return "\n".join(out_lines)


def parse_printed_page_footer(clean_text: str) -> str | None:
    lines = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1]
    # e.g. "Rev. 11/30/2022 86" or "Rev. 11/30/2022 ii"
    m = re.search(r"Rev\.\s*\d{2}/\d{2}/\d{4}\s+([ivxlcdm]+|\d+)$", last, re.I)
    if m:
        return m.group(1)
    if re.fullmatch(r"([ivxlcdm]+|\d+)", last, re.I):
        return last
    return None


def extract_contract_pages(pdf_path: Path, pages_json_path: Path) -> dict[str, Any]:
    if not shutil.which("pdftotext") or not shutil.which("pdfinfo"):
        raise RuntimeError("poppler utilities `pdftotext` and `pdfinfo` are required on PATH")

    info_out = subprocess.check_output(["pdfinfo", str(pdf_path)]).decode("utf-8", errors="replace")
    m_pages = re.search(r"^Pages:\s+(\d+)", info_out, re.M)
    if not m_pages:
        raise RuntimeError("Could not determine page count via pdfinfo")
    expected_pages = int(m_pages.group(1))

    raw_text = subprocess.check_output(["pdftotext", "-layout", str(pdf_path), "-"]).decode(
        "utf-8", errors="replace"
    )
    raw_pages = raw_text.split("\x0c")
    # pdftotext emits a trailing form-feed after the final page
    if len(raw_pages) == expected_pages + 1 and raw_pages[-1].strip() == "":
        raw_pages = raw_pages[:-1]
    if len(raw_pages) != expected_pages:
        raise RuntimeError(
            f"Page count mismatch: pdfinfo={expected_pages}, pdftotext split={len(raw_pages)}"
        )

    pages_records: list[dict[str, Any]] = []
    for idx, raw_p in enumerate(raw_pages, start=1):
        clean_p = normalize_layout_page(raw_p)
        printed = parse_printed_page_footer(clean_p)
        pages_records.append(
            {
                "page_number": idx,
                "printed_page": printed,
                "char_count": len(clean_p),
                "word_count": len(clean_p.split()),
                "text": clean_p,
            }
        )

    # Detect key audit clauses with exact 1-indexed PDF page numbers
    clause_patterns: dict[str, list[str]] = {
        "table_of_contents": [r"\bTable of Contents\b"],
        "general_conditions_articles": [r"\bArticle\s+\d+\."],
        "gmp_and_contingency": [
            r"Guaranteed Maximum Price",
            r"Contractor[’']s Contingency",
            r"GMP Buyout Process",
            r"\b11\.8\.4\b",
        ],
        "change_order_rules": [
            r"\bArticle 11\.\s*Changes\b",
            r"\bChange Order\b",
            r"Pricing Change Order Work",
            r"Unilateral Change Order",
        ],
        "markup_caps": [
            r"Pricing Change Order Work",
            r"fifteen\s*\(15\)\s*percent",
            r"ten\s*\(10\)\s*percent.*subcontracted",
            r"percentage mark-up on any Change Order",
            r"\b11\.8\.1\.1\b",
            r"\b11\.8\.2\b",
            r"\b11\.8\.4\b",
        ],
        "notice_deadlines": [
            r"within twenty-one\s*\(21\)\s*days",
            r"within fifteen\s*\(15\)\s*days",
            r"within twenty-four\s*\(24\)\s*hours",
            r"within ten\s*\(10\)\s*days",
            r"within thirty\s*\(30\)\s*days",
            r"written notice",
        ],
        "retainage_and_pay_apps": [
            r"\bArticle 10\.\s*Payments\b",
            r"\b10\.3\.2\b",
            r"retainage,\s*five\s*\(5\)\s*percent",
            r"sixty-five\s*\(65\)\s*percent",
            r"Application for Payment",
            r"Schedule of Values",
        ],
        "disputes_and_audit_rights": [
            r"\bArticle 15\.\s*Dispute Resolution\b",
            r"\b16\.4\b",
            r"Administrative Inspections and Audits",
            r"Chapter 2260",
        ],
    }

    detected_pages: dict[str, list[int]] = {}
    for key, pats in clause_patterns.items():
        compiled = [re.compile(p, re.I) for p in pats]
        hits = [
            rec["page_number"]
            for rec in pages_records
            if any(rx.search(rec["text"]) for rx in compiled)
        ]
        detected_pages[key] = hits

    # Pinpoint specific high-value audit anchor clauses
    anchor_specs = [
        ("gmp_definition", r"1\.25\s+Contractor[’']s Contingency"),
        ("allowance_to_owner_contingency", r"1\.3\s+Allowance\(s\)"),
        ("schedule_of_values_21d", r"10\.1\.1\s+No progress payments"),
        ("pay_app_separate_markup_lines", r"10\.1\.1\.1\b"),
        ("ae_certification_5d", r"10\.2\.3\s+Certification by Architect/Engineer"),
        ("retainage_5pct_and_65pct_release", r"10\.3\.2\s+Retainage"),
        ("subcontractor_retainage_cap", r"10\.3\.2\.3\b"),
        ("ccp_objection_15d", r"11\.1\.3\.1\b"),
        ("co_execution_30d_and_10d", r"11\.1\.3\.3\b"),
        ("gmp_buyout_process", r"11\.1\.4\s+GMP Buyout Process"),
        ("ccr_response_21d", r"11\.7\.2\b"),
        ("emergency_verbal_24h_notice", r"11\.7\.3\b"),
        ("markup_cap_self_performed_15_10_7_5", r"11\.8\.1\.1\b"),
        ("markup_cap_subcontracted_10_7_5_5", r"11\.8\.2\b"),
        ("net_addition_only_no_consequential", r"11\.8\.3\b"),
        ("gmp_zero_markup_unless_gmp_increases", r"11\.8\.4\b"),
        ("dispute_resolution_ch2260", r"15\.2\s+Unresolved Contractor Disputes"),
        ("sao_audit_rights", r"16\.4\s+Administrative Inspections and Audits"),
    ]
    anchor_clauses: dict[str, dict[str, Any]] = {}
    for anchor_name, pat in anchor_specs:
        rx = re.compile(pat, re.I)
        for rec in pages_records:
            m = rx.search(rec["text"])
            if m:
                start = max(0, m.start() - 40)
                end = min(len(rec["text"]), m.end() + 260)
                snippet = " ".join(rec["text"][start:end].split())
                anchor_clauses[anchor_name] = {
                    "page_number": rec["page_number"],
                    "printed_page": rec["printed_page"],
                    "excerpt": snippet,
                }
                break

    payload = {
        "document_title": CONTRACT_SPEC["title"],
        "institution": CONTRACT_SPEC["institution"],
        "source_url": CONTRACT_SPEC["url"],
        "pdf_path": str(pdf_path.resolve()),
        "pdf_sha256": sha256_file(pdf_path),
        "extractor": "pdftotext -layout (poppler) + normalized whitespace",
        "page_count": len(pages_records),
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "key_clause_pages": detected_pages,
        "anchor_clauses": anchor_clauses,
        "pages": pages_records,
    }

    tmp_json = pages_json_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_json.replace(pages_json_path)

    char_counts = sorted(r["char_count"] for r in pages_records)
    non_empty_pages = sum(1 for c in char_counts if c >= 50)
    total_chars = sum(char_counts)
    total_words = sum(r["word_count"] for r in pages_records)

    print(
        f"[contract] Extracted {len(pages_records)} pages ({non_empty_pages} non-empty, "
        f"{total_chars:,} chars, {total_words:,} words) -> {pages_json_path.name}",
        flush=True,
    )

    return {
        "title": CONTRACT_SPEC["title"],
        "institution": CONTRACT_SPEC["institution"],
        "source_url": CONTRACT_SPEC["url"],
        "pdf_path": str(pdf_path.resolve()),
        "pdf_bytes": pdf_path.stat().st_size,
        "pdf_sha256": payload["pdf_sha256"],
        "pages_json_path": str(pages_json_path.resolve()),
        "pages_json_bytes": pages_json_path.stat().st_size,
        "pages_json_sha256": sha256_file(pages_json_path),
        "page_count": len(pages_records),
        "non_empty_pages": non_empty_pages,
        "total_chars": total_chars,
        "total_words": total_words,
        "min_page_chars": char_counts[0] if char_counts else 0,
        "median_page_chars": char_counts[len(char_counts) // 2] if char_counts else 0,
        "max_page_chars": char_counts[-1] if char_counts else 0,
        "key_clause_pages": detected_pages,
        "anchor_clauses": anchor_clauses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download real public Construction GMP construction datasets + GMP contract.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    dataset_metas: list[dict[str, Any]] = []
    for spec in SOCRATA_DATASETS:
        csv_path = RAW_DIR / spec["filename"]
        meta = download_socrata_csv(spec, csv_path, force=args.force)
        dataset_metas.append(meta)

    sqlite_meta = build_sqlite_db(dataset_metas, RAW_DIR / "construction_public.sqlite")

    pdf_path = download_contract_pdf(RAW_DIR / CONTRACT_SPEC["filename"], force=args.force)
    contract_meta = extract_contract_pages(pdf_path, RAW_DIR / CONTRACT_SPEC["pages_json"])

    total_rows = sum(m["row_count"] for m in dataset_metas)
    manifest = {
        "benchmark": "Construction GMP Public Construction Audit Corpus",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reproduce_command": "python3 benchmarks/construction_gmp/download_data.py",
        "raw_dir": str(RAW_DIR.resolve()),
        "total_public_rows": total_rows,
        "datasets": dataset_metas,
        "sqlite_bundle": sqlite_meta,
        "contract": contract_meta,
    }

    manifest_path = RAW_DIR / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - t0
    print("\n=== DONE ===")
    print(f"Total public construction rows : {total_rows:,}")
    for m in dataset_metas:
        print(f"  - {m['name']}: {m['row_count']:,} rows, {m['column_count']} cols, {m['bytes']:,} bytes")
    print(f"SQLite bundle                  : {sqlite_meta['path']} ({sqlite_meta['bytes']:,} bytes)")
    print(
        f"Contract PDF                   : {contract_meta['page_count']} pages, "
        f"{contract_meta['total_words']:,} words ({contract_meta['pdf_bytes']:,} bytes)"
    )
    print(f"Detected anchor clauses        : {len(contract_meta['anchor_clauses'])} / 18")
    print(f"Manifest                       : {manifest_path}")
    print(f"Elapsed                        : {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
