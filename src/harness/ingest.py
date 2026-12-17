"""Universal Messy-Folder Ingester (`harness.ingest`).

Converts any chaotic folder of real-world files (`.pdf` text or scanned, multi-sheet
`.xlsx`, `.csv`/`.tsv`, `.docx`, `.json`, `.txt`/`.md`) in 1 command into:
  1. `<output_dir>/ingested_ledger.sqlite` — clean, normalized SQLite database (WAL mode +
     helpful indexes) with `_source_file` / `_source_row` provenance on every row, preserved
     `<col>_raw` columns whenever dirty currency/dates are normalized, and an automatic
     `_entity_clusters` vendor/entity deduplication table.
  2. `<output_dir>/documents.sqlite` + `<output_dir>/documents_pages.json` — lossless
     1-indexed multi-document page store with SQLite FTS5 full-text search and automatic
     `pdftoppm` + `tesseract` OCR fallback for scanned PDF pages.
  3. `<output_dir>/ingest_manifest.json` — Data Quality X-Ray summarizing every ingested
     file, table schema, null rates, currency/date parse counts, vendor alias clusters,
     exact/near-duplicate candidates, scanned OCR pages, and parse warnings.

Zero heavy third-party Python dependencies: uses Python stdlib (`zipfile`, `xml.etree`,
`csv`, `sqlite3`, `difflib`, `datetime`) plus system CLI tools (`pdfinfo`, `pdftotext`,
`pdftoppm`, `tesseract`) when present.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from difflib import SequenceMatcher
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any
import xml.etree.ElementTree as ET
import zipfile


# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".hg",
    ".svn",
}

TABULAR_EXTS = {".csv", ".tsv", ".xlsx", ".json"}
DOCUMENT_EXTS = {".pdf", ".docx", ".txt", ".md"}

NULL_TOKENS = {"", "n/a", "na", "null", "none", "nil", "nan", "-", "--", "—", "–"}

_SQLITE_RESERVED = {
    "abort", "action", "add", "after", "all", "alter", "analyze", "and", "as",
    "asc", "attach", "autoincrement", "before", "begin", "between", "by",
    "cascade", "case", "cast", "check", "collate", "column", "commit",
    "conflict", "constraint", "create", "cross", "current_date", "current_time",
    "current_timestamp", "database", "default", "deferrable", "deferred",
    "delete", "desc", "detach", "distinct", "drop", "each", "else", "end",
    "escape", "except", "exclusive", "exists", "explain", "fail", "for",
    "foreign", "from", "full", "glob", "group", "having", "if", "ignore",
    "immediate", "in", "index", "indexed", "initially", "inner", "insert",
    "instead", "intersect", "into", "is", "isnull", "join", "key", "left",
    "like", "limit", "match", "natural", "no", "not", "notnull", "null", "of",
    "offset", "on", "or", "order", "outer", "plan", "pragma", "primary",
    "query", "raise", "recursive", "references", "regexp", "reindex", "release",
    "rename", "replace", "restrict", "right", "rollback", "row", "savepoint",
    "select", "set", "table", "temp", "temporary", "then", "to", "transaction",
    "trigger", "union", "unique", "update", "using", "vacuum", "values", "view",
    "virtual", "when", "where", "with", "without",
}

_DATE_COL_HINTS = (
    "date", "dt", "paid_on", "due_on", "created_at", "updated_at",
    "posted_on", "issued_on", "billing_period", "period_start", "period_end",
    "service_date", "invoice_date", "payment_date", "check_date", "bill_date",
    "start_date", "end_date", "effective_date", "posting_date", "txn_date",
)

_ENTITY_COL_EXACT = {
    "vendor", "supplier", "payee", "merchant", "contractor", "subcontractor",
    "client", "customer", "company", "entity", "party", "counterparty",
    "organization", "org", "firm", "remit_to", "billed_by", "pay_to",
    "vendor_name", "supplier_name", "payee_name", "merchant_name",
    "contractor_name", "subcontractor_name", "client_name", "customer_name",
    "company_name", "entity_name", "business_name", "account_name",
    "organization_name", "counterparty_name", "beneficiary", "issuer",
    "creditor", "debtor", "seller", "buyer", "owner",
}

_ENTITY_COL_EXCLUDE_SUBSTRS = (
    "_id", "id_", "code", "number", "num", "no", "email", "phone", "tel",
    "address", "addr", "city", "state", "zip", "postal", "country", "url",
    "website", "note", "desc", "memo", "comment", "status", "type", "category",
    "date", "amount", "total", "price", "cost", "fee", "tax", "file", "path",
    "raw", "currency",
)

_AMOUNT_COL_HINTS = (
    "amount", "amt", "total", "subtotal", "balance", "price", "cost", "fee",
    "payment", "paid", "charge", "credit", "debit", "net", "gross", "budget",
    "invoice_total", "line_total", "ext_price", "extended", "value", "sum",
)

_LEGAL_SUFFIX_STOPWORDS = {
    "LLC", "INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY",
    "LTD", "LIMITED", "LP", "LLP", "LLLP", "PLLC", "PC", "PA", "PLC",
    "GMBH", "AG", "SA", "SARL", "BV", "NV", "PTY", "DBA", "THE", "AND", "OF",
}

_TRADE_STEM_MAP = {
    "ELECTRICAL": "ELECTRIC",
    "ELECTRICS": "ELECTRIC",
    "ELECTRICIAN": "ELECTRIC",
    "ELECTRICIANS": "ELECTRIC",
    "ELEC": "ELECTRIC",
    "ELECT": "ELECTRIC",
    "MECHANICAL": "MECHANIC",
    "MECH": "MECHANIC",
    "CONSTRUCTION": "CONSTRUCT",
    "CONST": "CONSTRUCT",
    "CONSTR": "CONSTRUCT",
    "CONTRACTING": "CONTRACT",
    "CONTRACTORS": "CONTRACT",
    "CONTRACTOR": "CONTRACT",
    "ENGINEERING": "ENGINEER",
    "ENGINEERS": "ENGINEER",
    "ENG": "ENGINEER",
    "SERVICES": "SERVIC",
    "SERVICE": "SERVIC",
    "SVCS": "SERVIC",
    "SVC": "SERVIC",
    "SOLUTIONS": "SOLUT",
    "SOLUTION": "SOLUT",
    "SUPPLIES": "SUPPLI",
    "SUPPLY": "SUPPLI",
    "SYSTEMS": "SYSTEM",
    "PLUMBING": "PLUMB",
    "PLUMBERS": "PLUMB",
    "PLUMBER": "PLUMB",
    "HEATING": "HEAT",
    "COOLING": "COOL",
    "ENTERPRISES": "ENTERPRIS",
    "ENTERPRISE": "ENTERPRIS",
    "ASSOCIATES": "ASSOC",
    "ASSOCIATE": "ASSOC",
    "MANAGEMENT": "MGMT",
    "CONSULTING": "CONSULT",
    "CONSULTANTS": "CONSULT",
    "CONSULTANT": "CONSULT",
    "TECHNOLOGIES": "TECH",
    "TECHNOLOGY": "TECH",
    "LOGISTICS": "LOGIST",
    "LOGISTIC": "LOGIST",
    "INDUSTRIES": "INDUSTR",
    "INDUSTRIAL": "INDUSTR",
    "INDUSTRY": "INDUSTR",
    "BUILDING": "BUILD",
    "BUILDERS": "BUILD",
    "BUILDER": "BUILD",
    "GENERAL": "GENER",
    "GEN": "GENER",
    "NATIONAL": "NATION",
    "NATL": "NATION",
    "INTERNATIONAL": "INTERNATION",
    "INTL": "INTERNATION",
    "MAINTENANCE": "MAINT",
    "EQUIPMENT": "EQUIP",
    "MATERIALS": "MATERI",
    "MATERIAL": "MATERI",
    "DISTRIBUTORS": "DISTRIBUT",
    "DISTRIBUTION": "DISTRIBUT",
    "DIST": "DISTRIBUT",
    "PROPERTIES": "PROPERT",
    "PROPERTY": "PROPERT",
    "TRANSPORTATION": "TRANSPORT",
    "TRANSPORT": "TRANSPORT",
    "TRUCKING": "TRUCK",
    "EXCAVATING": "EXCAVAT",
    "EXCAVATION": "EXCAVAT",
    "ROOFING": "ROOF",
    "PAINTING": "PAINT",
    "FLOORING": "FLOOR",
    "LANDSCAPING": "LANDSCAP",
    "HOLDINGS": "HOLD",
    "GROUP": "GROUP",
    "GRP": "GROUP",
    "PARTNERS": "PARTNER",
}

_GENERIC_TRADE_TOKENS = {
    "ELECTRIC", "MECHANIC", "CONSTRUCT", "CONTRACT", "ENGINEER", "SERVIC",
    "SOLUT", "SUPPLI", "SYSTEM", "PLUMB", "HEAT", "COOL", "ENTERPRIS",
    "ASSOC", "MGMT", "CONSULT", "TECH", "LOGIST", "INDUSTR", "BUILD",
    "GENER", "NATION", "INTERNATION", "MAINT", "EQUIP", "MATERI",
    "DISTRIBUT", "PROPERT", "TRANSPORT", "GROUP", "PARTNER", "HOLD",
    "ROOF", "PAINT", "FLOOR", "LANDSCAP", "TRUCK", "EXCAVAT", "CONCRETE",
}

_CURRENCY_PREFIX_RE = re.compile(
    r"^(?:USD|CAD|EUR|GBP|AUD|NZD|CHF)?\s*[\$€£¥]\s*",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX_RE = re.compile(
    r"\s*(?:USD|CAD|EUR|GBP|AUD|NZD|CHF|[\$€£¥])$",
    re.IGNORECASE,
)
_PURE_NUM_RE = re.compile(
    r"^(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)$"
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_DATETIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?$"
)
_YMD_SLASH_RE = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")
_MDY_RE = re.compile(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2}|\d{4})$")
_CELL_REF_RE = re.compile(r"^([A-Za-z]+)(\d+)$")

_MONTH_NAMES = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_DAY_YEAR_RE = re.compile(
    r"^([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{2}|\d{4})$"
)
_DAY_MONTH_YEAR_RE = re.compile(
    r"^(\d{1,2})[\s-]+([A-Za-z]{3,9})\.?[\s-]+(\d{2}|\d{4})$"
)

# Built-in Excel date/time numFmtIds (OOXML ECMA-376)
_EXCEL_BUILTIN_DATE_IDS = {14, 15, 16, 17, 18, 19, 20, 21, 22, 45, 46, 47}

_XLSX_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XLSX_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XLSX_NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_DOCX_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class _ExcelDateCell:
    """Internal marker preserving raw Excel serial alongside converted ISO date."""
    raw_serial: str
    iso_date: str


@dataclass
class PageRecord:
    doc_id: str
    source_file: str
    page_number: int
    text: str
    ocr_used: bool = False
    char_count: int = 0
    word_count: int = 0

    def __post_init__(self) -> None:
        if self.char_count == 0 and self.text:
            self.char_count = len(self.text)
        if self.word_count == 0 and self.text:
            self.word_count = len(self.text.split())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentSummary:
    doc_id: str
    title: str
    source_file: str
    file_type: str
    page_count: int
    total_chars: int
    ocr_pages: list[int] = field(default_factory=list)
    ocr_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ColumnSummary:
    name: str
    sql_type: str
    semantic_type: str
    null_count: int
    null_rate: float
    currency_parsed: int = 0
    date_parsed: int = 0
    parse_failures: int = 0
    has_raw_column: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TableSummary:
    table_name: str
    source_file: str
    sheet_name: str | None
    row_count: int
    columns: list[ColumnSummary]
    null_rates: dict[str, float]
    currency_parse_count: int
    date_parse_count: int
    exact_duplicate_rows: int
    near_duplicate_candidates: int
    entity_columns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["columns"] = [c.to_dict() for c in self.columns]
        return d


@dataclass
class EntityClusterSummary:
    cluster_id: str
    canonical_name: str
    normalized_key: str
    variants: list[str]
    variant_count: int
    total_occurrences: int
    source_tables: list[str]
    source_columns: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestReport:
    input_dir: str
    output_dir: str
    ledger_db_path: str
    documents_db_path: str
    documents_pages_path: str
    manifest_path: str
    files_ingested: list[dict[str, Any]]
    tables: list[TableSummary]
    documents: list[DocumentSummary]
    entity_clusters: list[EntityClusterSummary]
    warnings: list[str]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dir": self.input_dir,
            "output_dir": self.output_dir,
            "ledger_db_path": self.ledger_db_path,
            "documents_db_path": self.documents_db_path,
            "documents_pages_path": self.documents_pages_path,
            "manifest_path": self.manifest_path,
            "files_ingested": self.files_ingested,
            "tables": [t.to_dict() for t in self.tables],
            "documents": [d.to_dict() for d in self.documents],
            "entity_clusters": [c.to_dict() for c in self.entity_clusters],
            "warnings": self.warnings,
            "stats": self.stats,
        }


# ---------------------------------------------------------------------------
# Identifier, Money, and Date Normalization Helpers
# ---------------------------------------------------------------------------


def sanitize_identifier(name: str, fallback: str = "col", prefix_digit: str = "c_") -> str:
    """Convert any messy header, filename, or sheet name into a safe SQLite identifier."""
    cleaned = str(name or "").lstrip("\ufeff").strip().lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"{prefix_digit}{cleaned}"
    if cleaned in _SQLITE_RESERVED:
        cleaned = f"{cleaned}_val"
    return cleaned


def _dedupe_column_names(raw_headers: list[str]) -> list[str]:
    reserved = {"_source_file", "_source_row"}
    seen: dict[str, int] = {}
    out: list[str] = []
    for idx, hdr in enumerate(raw_headers, start=1):
        base = sanitize_identifier(hdr, fallback=f"col_{idx}")
        if base in reserved:
            base = f"src{base}"
        count = seen.get(base, 0)
        if count == 0:
            seen[base] = 1
            out.append(base)
        else:
            candidate = f"{base}_{count + 1}"
            while candidate in seen or candidate in reserved:
                count += 1
                candidate = f"{base}_{count + 1}"
            seen[base] = count + 1
            seen[candidate] = 1
            out.append(candidate)
    return out


def _make_unique_name(base: str, existing: set[str]) -> str:
    if base not in existing:
        existing.add(base)
        return base
    i = 2
    while f"{base}_{i}" in existing:
        i += 1
    unique = f"{base}_{i}"
    existing.add(unique)
    return unique


def _is_null_like(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, _ExcelDateCell):
        return False
    if isinstance(val, str):
        return val.strip().lower() in NULL_TOKENS
    return False


def excel_serial_to_iso(serial: float | int, date_1904: bool = False) -> str | None:
    """Convert an Excel serial date number to ISO YYYY-MM-DD (or YYYY-MM-DDTHH:MM:SS)."""
    try:
        num = float(serial)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or num < 1 or num > 2958465:  # up to year 9999
        return None

    days = int(math.floor(num))
    frac = num - days

    if date_1904:
        base = datetime(1904, 1, 1)
        dt = base + timedelta(days=days)
    else:
        # Excel 1900 date system inherits Lotus 1-2-3's leap year bug (Feb 29, 1900 = serial 60)
        if days >= 60:
            base = datetime(1899, 12, 30)
        else:
            base = datetime(1899, 12, 31)
        dt = base + timedelta(days=days)

    seconds = int(round(frac * 86400))
    if seconds >= 86400:
        dt += timedelta(days=1)
        seconds = 0
    if seconds > 0:
        dt += timedelta(seconds=seconds)
        return dt.strftime("%Y-%m-%dT%H:%M:%S")
    return dt.strftime("%Y-%m-%d")


def _expand_two_digit_year(yy: int) -> int:
    return 1900 + yy if yy >= 70 else 2000 + yy


def parse_date_value(
    val: Any,
    *,
    allow_excel_serial: bool = False,
    date_1904: bool = False,
) -> tuple[str | None, bool]:
    """Parse messy date strings or Excel serials into ISO dates.

    Returns `(iso_str_or_None, was_normalized)`.
    """
    if isinstance(val, _ExcelDateCell):
        return val.iso_date, True

    if _is_null_like(val):
        return None, False

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if allow_excel_serial and 20000 <= float(val) <= 73050:
            iso = excel_serial_to_iso(val, date_1904=date_1904)
            if iso:
                return iso, True
        return None, False

    s = str(val).strip()
    if not s:
        return None, False

    # Pure ISO YYYY-MM-DD
    m = _ISO_DATE_RE.match(s)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.isoformat(), False
        except ValueError:
            return None, False

    # ISO datetime
    m = _ISO_DATETIME_RE.match(s)
    if m:
        try:
            yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
            hh, mm = int(m.group(4)), int(m.group(5))
            ss = int(m.group(6) or 0)
            dt = datetime(yr, mo, dy, hh, mm, ss)
            if hh == 0 and mm == 0 and ss == 0:
                return dt.strftime("%Y-%m-%d"), True
            iso = dt.strftime("%Y-%m-%dT%H:%M:%S")
            return iso, (iso != s)
        except ValueError:
            return None, False

    # YYYY/MM/DD
    m = _YMD_SLASH_RE.match(s)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d.isoformat(), True
        except ValueError:
            return None, False

    # MM/DD/YYYY, M/D/YYYY, MM-DD-YYYY, MM/DD/YY (with DD/MM fallback if first > 12)
    m = _MDY_RE.match(s)
    if m:
        a, b, yr_s = int(m.group(1)), int(m.group(2)), m.group(3)
        yr = int(yr_s) if len(yr_s) == 4 else _expand_two_digit_year(int(yr_s))
        if 1900 <= yr <= 2100:
            mo, dy = (a, b) if a <= 12 else (b, a)
            try:
                d = date(yr, mo, dy)
                return d.isoformat(), True
            except ValueError:
                return None, False

    # Month Day, Year (e.g. Jan 15, 2025)
    m = _MONTH_DAY_YEAR_RE.match(s)
    if m:
        mo = _MONTH_NAMES.get(m.group(1).lower())
        if mo:
            dy = int(m.group(2))
            yr_s = m.group(3)
            yr = int(yr_s) if len(yr_s) == 4 else _expand_two_digit_year(int(yr_s))
            try:
                return date(yr, mo, dy).isoformat(), True
            except ValueError:
                return None, False

    # Day-Mon-Year (e.g. 15-Jan-2025)
    m = _DAY_MONTH_YEAR_RE.match(s)
    if m:
        mo = _MONTH_NAMES.get(m.group(2).lower())
        if mo:
            dy = int(m.group(1))
            yr_s = m.group(3)
            yr = int(yr_s) if len(yr_s) == 4 else _expand_two_digit_year(int(yr_s))
            try:
                return date(yr, mo, dy).isoformat(), True
            except ValueError:
                return None, False

    # Numeric string as Excel serial date when column is clearly a date column
    if allow_excel_serial and re.match(r"^\d{5}(?:\.\d+)?$", s):
        num = float(s)
        if 20000 <= num <= 73050:
            iso = excel_serial_to_iso(num, date_1904=date_1904)
            if iso:
                return iso, True

    return None, False


def parse_money_or_number(val: Any) -> tuple[float | int | None, bool, str]:
    """Parse dirty money/numeric values like '$12,345.67', '($1,200.50)', '(1,200.50)', '1200-'.

    Returns `(parsed_value, was_dirty, kind)` where `kind` is one of:
      `"null"`, `"currency"`, `"float"`, `"int"`, `"invalid"`.
    """
    if isinstance(val, _ExcelDateCell):
        return None, False, "invalid"
    if _is_null_like(val):
        return None, False, "null"
    if isinstance(val, bool):
        return None, False, "invalid"
    if isinstance(val, int):
        return val, False, "int"
    if isinstance(val, float):
        if not math.isfinite(val):
            return None, False, "null"
        return val, False, "float"

    raw = str(val)
    s = raw.strip()
    if not s:
        return None, False, "null"

    # Never confuse ISO dates or slash dates with numbers
    if _ISO_DATE_RE.match(s) or _MDY_RE.match(s) or _YMD_SLASH_RE.match(s):
        return None, False, "invalid"

    # Keep percentages as text to avoid 5% -> 5.0 vs 0.05 ambiguity
    if "%" in s:
        return None, False, "invalid"

    was_dirty = (raw != s)
    is_currency = False
    negative = False

    # Accounting parentheses: ($1,200.50) or (1,200.50)
    if s.startswith("(") and s.endswith(")"):
        negative = True
        was_dirty = True
        is_currency = True
        s = s[1:-1].strip()

    # Leading sign before currency symbol: -$1,200.50 or +$1,200.50
    if s.startswith("-"):
        negative = not negative
        s = s[1:].strip()
    elif s.startswith("+"):
        was_dirty = True
        s = s[1:].strip()

    # Currency prefix: $, USD $, €, £
    m_pre = _CURRENCY_PREFIX_RE.match(s)
    if m_pre:
        is_currency = True
        was_dirty = True
        s = s[m_pre.end():].strip()

    # Sign after currency symbol: $-1,200.50
    if s.startswith("-"):
        negative = not negative
        was_dirty = True
        s = s[1:].strip()
    elif s.startswith("+"):
        was_dirty = True
        s = s[1:].strip()

    # Currency suffix: 1,200.50 USD
    m_suf = _CURRENCY_SUFFIX_RE.search(s)
    if m_suf:
        is_currency = True
        was_dirty = True
        s = s[:m_suf.start()].strip()

    # Trailing accounting minus: 1,200.50-
    if s.endswith("-"):
        negative = not negative
        was_dirty = True
        is_currency = True
        s = s[:-1].strip()

    if not _PURE_NUM_RE.match(s):
        return None, False, "invalid"

    # Preserve leading-zero codes (zip codes, account codes like "02138")
    if not is_currency and "." not in s and "," not in s and len(s) > 1 and s.startswith("0"):
        return None, False, "invalid"

    if "," in s:
        was_dirty = True
        s_clean = s.replace(",", "")
    else:
        s_clean = s

    try:
        if "." in s_clean or is_currency:
            num = float(s_clean)
            if negative:
                num = -num
            # Normalize -0.0 -> 0.0
            if num == 0.0:
                num = 0.0
            kind = "currency" if is_currency else "float"
            return num, was_dirty, kind
        else:
            num_i = int(s_clean)
            if negative:
                num_i = -num_i
            return num_i, was_dirty, "int"
    except ValueError:
        return None, False, "invalid"


# ---------------------------------------------------------------------------
# Vendor / Entity Normalization & Deterministic Clustering
# ---------------------------------------------------------------------------


def normalize_entity_name(raw: str) -> tuple[str, list[str]]:
    """Deterministically normalize a messy vendor/entity name into `(key, tokens)`.

    Handles punctuation, dotted or spaced initials (`J.R.`, `J R` -> `JR`),
    legal suffixes (`LLC`, `Inc.`, `Corp.`, `Ltd.`, etc.), and common trade stems
    (`Electrical` -> `ELECTRIC`, `Services` -> `SERVIC`, etc.).
    """
    text = str(raw or "").upper().strip()
    if not text:
        return "", []

    # Normalize apostrophes out (`O'REILLY` -> `OREILLY`)
    text = re.sub(r"['’`]", "", text)
    # Replace non-alphanumeric separators with spaces
    text = re.sub(r"[^A-Z0-9]+", " ", text).strip()
    raw_tokens = [t for t in text.split() if t]
    if not raw_tokens:
        return "", []

    # Collapse consecutive single-letter tokens into initials:
    # ["J", "R", "ELECTRIC"] -> ["JR", "ELECTRIC"]
    # ["L", "L", "C"] -> ["LLC"]
    merged: list[str] = []
    i = 0
    while i < len(raw_tokens):
        if len(raw_tokens[i]) == 1 and raw_tokens[i].isalpha():
            j = i
            while j < len(raw_tokens) and len(raw_tokens[j]) == 1 and raw_tokens[j].isalpha():
                j += 1
            if j - i >= 2:
                merged.append("".join(raw_tokens[i:j]))
                i = j
                continue
        merged.append(raw_tokens[i])
        i += 1

    # Strip legal suffixes and connector stopwords (keep original if everything would be stripped)
    filtered = [t for t in merged if t not in _LEGAL_SUFFIX_STOPWORDS]
    if not filtered:
        filtered = merged

    # Apply deterministic trade stemmer + light plural normalization
    stemmed: list[str] = []
    for tok in filtered:
        if tok in _TRADE_STEM_MAP:
            stemmed.append(_TRADE_STEM_MAP[tok])
        elif len(tok) > 4 and tok.endswith("S") and not tok.endswith(("SS", "US", "IS")):
            base = tok[:-1]
            stemmed.append(_TRADE_STEM_MAP.get(base, base))
        else:
            stemmed.append(tok)

    key = " ".join(stemmed)
    return key, stemmed


def _tokens_soft_match(a: str, b: str) -> bool:
    if a == b:
        return True
    if a.isdigit() or b.isdigit():
        return a == b
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 4 and longer.startswith(shorter):
        return True
    if len(shorter) >= 4 and SequenceMatcher(None, a, b).ratio() >= 0.84:
        return True
    return False


def entity_similarity(raw_a: str, raw_b: str) -> float:
    """Compute deterministic similarity in [0.0, 1.0] between two messy entity names."""
    key_a, tok_a = normalize_entity_name(raw_a)
    key_b, tok_b = normalize_entity_name(raw_b)
    if not tok_a or not tok_b:
        return 0.0
    if key_a == key_b or sorted(tok_a) == sorted(tok_b):
        return 1.0

    # Never merge entities with differing numeric identifiers (e.g. "Unit 1" vs "Unit 2")
    nums_a = [t for t in tok_a if any(c.isdigit() for c in t)]
    nums_b = [t for t in tok_b if any(c.isdigit() for c in t)]
    if nums_a != nums_b and (nums_a or nums_b):
        return 0.0

    set_a, set_b = set(tok_a), set(tok_b)
    exact_jaccard = len(set_a & set_b) / len(set_a | set_b)

    # Soft token Jaccard (prefix / typo tolerant)
    matched_a = 0
    matched_distinctive = False
    for ta in set_a:
        if any(_tokens_soft_match(ta, tb) for tb in set_b):
            matched_a += 1
            if ta not in _GENERIC_TRADE_TOKENS:
                matched_distinctive = True
    matched_b = sum(1 for tb in set_b if any(_tokens_soft_match(tb, ta) for ta in set_a))
    union_approx = len(set_a) + len(set_b) - min(matched_a, matched_b)
    soft_jaccard = (min(matched_a, matched_b) / union_approx) if union_approx > 0 else 0.0

    # Token-sort SequenceMatcher ratio
    sort_a = " ".join(sorted(tok_a))
    sort_b = " ".join(sorted(tok_b))
    token_sort_ratio = SequenceMatcher(None, sort_a, sort_b).ratio()

    # Guard against merging two different companies that only share a generic trade word
    has_distinctive_a = any(t not in _GENERIC_TRADE_TOKENS for t in set_a)
    has_distinctive_b = any(t not in _GENERIC_TRADE_TOKENS for t in set_b)
    if has_distinctive_a and has_distinctive_b and not matched_distinctive:
        # Check if distinctive tokens themselves are very close typos (e.g. SMITH vs SMYTH)
        dist_a = [t for t in tok_a if t not in _GENERIC_TRADE_TOKENS]
        dist_b = [t for t in tok_b if t not in _GENERIC_TRADE_TOKENS]
        dist_ratio = SequenceMatcher(None, " ".join(sorted(dist_a)), " ".join(sorted(dist_b))).ratio()
        if dist_ratio < 0.78:
            return min(exact_jaccard, 0.5)

    # Blend soft Jaccard and token-sort ratio
    if soft_jaccard >= 0.99:
        return max(0.92, token_sort_ratio)
    return max(exact_jaccard, 0.55 * soft_jaccard + 0.45 * token_sort_ratio, token_sort_ratio if soft_jaccard >= 0.5 else 0.0)


def cluster_entities(
    observations: list[tuple[str, str, str]],
    threshold: float = 0.82,
) -> tuple[list[dict[str, Any]], list[EntityClusterSummary]]:
    """Deterministically cluster messy vendor/entity variants across tables.

    Args:
        observations: list of `(raw_variant, table_name, column_name)` tuples.
        threshold: minimum `entity_similarity` to merge two normalized keys.

    Returns:
        `(cluster_rows_for_sqlite, cluster_summaries)`
    """
    variant_counts: Counter[str] = Counter()
    variant_tables: dict[str, set[str]] = defaultdict(set)
    variant_cols: dict[str, set[str]] = defaultdict(set)

    for raw, tbl, col in observations:
        s = str(raw or "").strip()
        if not s or len(s) < 2 or s.lower() in NULL_TOKENS:
            continue
        variant_counts[s] += 1
        variant_tables[s].add(tbl)
        variant_cols[s].add(f"{tbl}.{col}")

    if not variant_counts:
        return [], []

    # Group raw variants by exact normalized_key first (O(N))
    key_to_variants: dict[str, list[str]] = defaultdict(list)
    key_tokens: dict[str, list[str]] = {}
    for raw in sorted(variant_counts.keys()):
        nkey, toks = normalize_entity_name(raw)
        if not nkey:
            continue
        key_to_variants[nkey].append(raw)
        key_tokens[nkey] = toks

    unique_keys = sorted(key_to_variants.keys())
    n = len(unique_keys)

    # Disjoint-set (Union-Find) with token-blocking for speed on large datasets
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Candidate blocking: keys sharing any 3-char token prefix or first 2 chars of first token
    blocks: dict[str, list[int]] = defaultdict(list)
    for idx, nkey in enumerate(unique_keys):
        toks = key_tokens[nkey]
        sigs: set[str] = set()
        for t in toks:
            if len(t) >= 2:
                sigs.add(f"p2:{t[:2]}")
            if len(t) >= 3:
                sigs.add(f"p3:{t[:3]}")
        if toks:
            sigs.add(f"f1:{toks[0][:1]}")
        for sig in sigs:
            blocks[sig].append(idx)

    seen_pairs: set[tuple[int, int]] = set()
    for members in blocks.values():
        # Guard against huge generic blocks; fall back cleanly
        if len(members) > 400:
            continue
        for i_pos in range(len(members)):
            i = members[i_pos]
            for j_pos in range(i_pos + 1, len(members)):
                j = members[j_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                if find(i) == find(j):
                    continue
                sim = entity_similarity(unique_keys[i], unique_keys[j])
                if sim >= threshold:
                    union(i, j)

    # Collect groups
    groups: dict[int, list[str]] = defaultdict(list)
    for idx, nkey in enumerate(unique_keys):
        groups[find(idx)].append(nkey)

    # Deterministic ordering of clusters by sorted canonical normalized_key
    ordered_groups = sorted(groups.values(), key=lambda ks: ks[0])

    sqlite_rows: list[dict[str, Any]] = []
    summaries: list[EntityClusterSummary] = []

    for cluster_num, nkeys in enumerate(ordered_groups, start=1):
        cluster_id = f"ent_{cluster_num:04d}"
        all_variants: list[str] = []
        for nk in nkeys:
            all_variants.extend(key_to_variants[nk])
        all_variants = sorted(set(all_variants))

        # Pick canonical_name: most frequent raw variant; tie-break by cleanest/alphabetical
        canonical_name = sorted(
            all_variants,
            key=lambda v: (-variant_counts[v], len(v), v.lower()),
        )[0]
        canonical_key, _ = normalize_entity_name(canonical_name)

        all_tables: set[str] = set()
        all_cols: set[str] = set()
        total_occ = 0
        for v in all_variants:
            total_occ += variant_counts[v]
            all_tables.update(variant_tables[v])
            all_cols.update(variant_cols[v])

        sorted_tables = sorted(all_tables)
        sorted_cols = sorted(all_cols)

        summaries.append(
            EntityClusterSummary(
                cluster_id=cluster_id,
                canonical_name=canonical_name,
                normalized_key=canonical_key,
                variants=all_variants,
                variant_count=len(all_variants),
                total_occurrences=total_occ,
                source_tables=sorted_tables,
                source_columns=sorted_cols,
            )
        )

        for v in all_variants:
            sim = round(entity_similarity(canonical_name, v), 4)
            sqlite_rows.append(
                {
                    "cluster_id": cluster_id,
                    "canonical_name": canonical_name,
                    "normalized_key": canonical_key,
                    "raw_variant": v,
                    "occurrence_count": variant_counts[v],
                    "variant_count": len(all_variants),
                    "similarity": sim,
                    "source_tables": json.dumps(sorted(variant_tables[v])),
                    "source_columns": json.dumps(sorted(variant_cols[v])),
                }
            )

    return sqlite_rows, summaries


# ---------------------------------------------------------------------------
# Tabular File Parsers (CSV/TSV, XLSX stdlib XML, JSON)
# ---------------------------------------------------------------------------


def _read_text_with_fallback(path: Path, warnings: list[str], rel_path: str) -> str:
    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        warnings.append(f"{rel_path}: non-UTF-8 encoding detected; decoded with cp1252/latin-1 fallback")
        try:
            return raw_bytes.decode("cp1252")
        except UnicodeDecodeError:
            return raw_bytes.decode("latin-1", errors="replace")


def _detect_delimiter(sample: str, ext: str) -> str:
    if ext == ".tsv":
        return "\t"
    lines = [ln for ln in sample.splitlines() if ln.strip()][:25]
    if not lines:
        return ","
    candidates = [",", "\t", ";", "|"]
    # Try Sniffer on the body slice (skipping up to 3 narrow preamble lines if present)
    sniff_lines = lines[3:] if len(lines) > 5 and lines[0].count(",") <= 1 and any(ln.count(",") >= 3 for ln in lines[2:8]) else lines
    try:
        dialect = csv.Sniffer().sniff("\n".join(sniff_lines), delimiters="".join(candidates))
        if dialect.delimiter in candidates:
            if any(dialect.delimiter in ln for ln in sniff_lines[:5]):
                return dialect.delimiter
    except csv.Error:
        pass
    # Fallback: count consistent occurrences across first 15 non-empty lines
    best_delim = ","
    best_score = 0
    for d in candidates:
        counts = [ln.count(d) for ln in lines[:15] if ln.count(d) > 0]
        if counts:
            mode_cnt = Counter(counts).most_common(1)[0]
            score = mode_cnt[1] * 10 + mode_cnt[0]
            if score > best_score:
                best_score = score
                best_delim = d
    return best_delim


def _is_header_like_row(cells: list[Any]) -> bool:
    """Return True if non-empty cells look predominantly like column header labels."""
    non_empty = [str(c).lstrip("\ufeff").strip() for c in cells if not _is_null_like(c) and str(c).strip() != ""]
    if len(non_empty) < 2:
        return False
    label_like = 0
    for val in non_empty:
        if len(val) > 80:
            continue
        _, _, num_kind = parse_money_or_number(val)
        iso_dt, _ = parse_date_value(val, allow_excel_serial=False)
        if num_kind in ("currency", "float", "int") or iso_dt is not None:
            continue
        if any(ch.isalpha() for ch in val):
            label_like += 1
    return (label_like / len(non_empty)) >= 0.6


def _detect_preamble_header_index(
    rows_cells: list[list[Any]],
    max_scan: int = 12,
) -> int:
    """Detect the 0-based index of the real header row when title/metadata preamble rows precede it.

    Conservative by design: only skips leading rows when row 0 is noticeably narrower than
    the table's true column width (>= 3 columns) and a subsequent row within `max_scan`
    matches the table body width.
    """
    if len(rows_cells) < 2:
        return 0

    widths = [
        sum(1 for c in r if not _is_null_like(c) and str(c).strip() != "")
        for r in rows_cells[: min(len(rows_cells), 50)]
    ]
    if len(widths) == 2:
        # Preserve classic 1-cell title banner above >=3-column header
        if widths[0] == 1 and widths[1] >= 3:
            return 1
        return 0

    later = sorted(widths[1:])
    target_width = later[int(0.75 * (len(later) - 1))]
    if target_width < 3:
        return 0

    # If row 0 is already at or near target width (and >= 3 cols), keep row 0 as header
    if widths[0] >= max(3, int(math.ceil(target_width * 0.6))):
        return 0

    min_hdr_width = max(3, int(math.ceil(target_width * 0.7)))
    scan_limit = min(len(rows_cells), max_scan)

    # First pass: prefer a wide row that also looks header-like (text labels)
    for idx in range(1, scan_limit):
        if widths[idx] >= min_hdr_width and _is_header_like_row(rows_cells[idx]):
            return idx

    # Second pass: fall back to the first row reaching min_hdr_width
    for idx in range(1, scan_limit):
        if widths[idx] >= min_hdr_width:
            return idx

    return 0


def parse_delimited_file(
    path: Path,
    rel_path: str,
    warnings: list[str],
) -> list[tuple[str | None, list[str], list[tuple[int, list[Any]]]]]:
    """Parse a CSV or TSV file, handling UTF-8 BOM, delimiter detection, preamble rows, and ragged rows."""
    text = _read_text_with_fallback(path, warnings, rel_path)
    if not text.strip():
        warnings.append(f"{rel_path}: file is empty")
        return []

    delimiter = _detect_delimiter(text[:8192], path.suffix.lower())
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)

    non_empty_rows: list[tuple[int, list[str]]] = []
    for row_idx, row in enumerate(reader, start=1):
        if not row or all(str(cell).strip() == "" for cell in row):
            continue
        non_empty_rows.append((row_idx, list(row)))

    if not non_empty_rows:
        return []

    header_idx = _detect_preamble_header_index([r for _, r in non_empty_rows[:50]])
    if header_idx > 0:
        skipped_nums = [non_empty_rows[i][0] for i in range(header_idx)]
        warnings.append(
            f"{rel_path}: skipped {header_idx} preamble row(s) {skipped_nums}; "
            f"using line {non_empty_rows[header_idx][0]} as header"
        )

    headers = [str(c).lstrip("\ufeff").strip() for c in non_empty_rows[header_idx][1]]
    rows: list[tuple[int, list[Any]]] = []
    ragged_count = 0

    for row_idx, row in non_empty_rows[header_idx + 1 :]:
        if len(row) < len(headers):
            ragged_count += 1
            row = list(row) + [""] * (len(headers) - len(row))
        elif len(row) > len(headers):
            ragged_count += 1
            extra_needed = len(row) - len(headers)
            start_n = len(headers) + 1
            for k in range(extra_needed):
                headers.append(f"extra_col_{start_n + k}")
            for _, prev_row in rows:
                prev_row.extend([""] * extra_needed)

        rows.append((row_idx, list(row)))

    if ragged_count > 0:
        warnings.append(f"{rel_path}: normalized {ragged_count} ragged row(s)")

    return [(None, headers, rows)]


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _is_excel_date_format_code(fmt_code: str) -> bool:
    """Heuristic check for OOXML custom date format codes."""
    if not fmt_code:
        return False
    # Strip quoted literals and bracketed color/locale tokens
    cleaned = re.sub(r'"[^"]*"', "", fmt_code)
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\\.", "", cleaned).lower()
    if any(ch in cleaned for ch in ("$", "#", "0", "%", "€", "£")):
        return False
    return bool(re.search(r"(?:yy|dd|mm|yyyy|mmm)", cleaned))


def _load_xlsx_date_styles(zf: zipfile.ZipFile) -> set[int]:
    """Return set of `cellXfs` style indices (`s` attribute) that format as dates."""
    if "xl/styles.xml" not in zf.namelist():
        return set()
    try:
        root = ET.fromstring(zf.read("xl/styles.xml"))
    except ET.ParseError:
        return set()

    custom_date_fmt_ids: set[int] = set()
    num_fmts = root.find(f"{{{_XLSX_NS_MAIN}}}numFmts")
    if num_fmts is not None:
        for nf in num_fmts.findall(f"{{{_XLSX_NS_MAIN}}}numFmt"):
            fmt_id_str = nf.attrib.get("numFmtId")
            fmt_code = nf.attrib.get("formatCode", "")
            if fmt_id_str and fmt_id_str.isdigit():
                if _is_excel_date_format_code(fmt_code):
                    custom_date_fmt_ids.add(int(fmt_id_str))

    date_xf_indices: set[int] = set()
    cell_xfs = root.find(f"{{{_XLSX_NS_MAIN}}}cellXfs")
    if cell_xfs is not None:
        for idx, xf in enumerate(cell_xfs.findall(f"{{{_XLSX_NS_MAIN}}}xf")):
            fmt_id_str = xf.attrib.get("numFmtId")
            if fmt_id_str and fmt_id_str.isdigit():
                fmt_id = int(fmt_id_str)
                if fmt_id in _EXCEL_BUILTIN_DATE_IDS or fmt_id in custom_date_fmt_ids:
                    date_xf_indices.add(idx)
    return date_xf_indices


def _load_xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    try:
        root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    except ET.ParseError:
        return []
    out: list[str] = []
    for si in root.findall(f"{{{_XLSX_NS_MAIN}}}si"):
        parts: list[str] = []
        for t in si.iter(f"{{{_XLSX_NS_MAIN}}}t"):
            if t.text:
                parts.append(t.text)
        out.append("".join(parts))
    return out


def parse_xlsx_file(
    path: Path,
    rel_path: str,
    warnings: list[str],
) -> list[tuple[str | None, list[str], list[tuple[int, list[Any]]]]]:
    """Parse ALL sheets of an `.xlsx` workbook using stdlib `zipfile` + `xml.etree`."""
    results: list[tuple[str | None, list[str], list[tuple[int, list[Any]]]]] = []
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        warnings.append(f"{rel_path}: failed to open xlsx zip ({exc})")
        return []

    with zf:
        names = set(zf.namelist())
        if "xl/workbook.xml" not in names:
            warnings.append(f"{rel_path}: missing xl/workbook.xml")
            return []

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        wb_pr = wb_root.find(f"{{{_XLSX_NS_MAIN}}}workbookPr")
        date_1904 = bool(wb_pr is not None and wb_pr.attrib.get("date1904") in ("1", "true", "True"))

        # Map relationship ID -> worksheet target path
        rel_map: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root.findall(f"{{{_XLSX_NS_PKG_REL}}}Relationship"):
                rid = rel.attrib.get("Id", "")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    target_norm = target.lstrip("/")
                    if not target_norm.startswith("xl/"):
                        target_norm = f"xl/{target_norm}"
                    rel_map[rid] = target_norm

        shared_strings = _load_xlsx_shared_strings(zf)
        date_xf_indices = _load_xlsx_date_styles(zf)

        sheets_el = wb_root.find(f"{{{_XLSX_NS_MAIN}}}sheets")
        if sheets_el is None:
            warnings.append(f"{rel_path}: workbook contains no sheets")
            return []

        for sheet_idx, sheet_el in enumerate(sheets_el.findall(f"{{{_XLSX_NS_MAIN}}}sheet"), start=1):
            sheet_name = sheet_el.attrib.get("name") or f"Sheet{sheet_idx}"
            rid = sheet_el.attrib.get(f"{{{_XLSX_NS_REL}}}id") or ""
            target_path = rel_map.get(rid) or f"xl/worksheets/sheet{sheet_idx}.xml"
            if target_path not in names:
                warnings.append(f"{rel_path}: worksheet '{sheet_name}' target '{target_path}' missing")
                continue

            try:
                ws_root = ET.fromstring(zf.read(target_path))
            except ET.ParseError as exc:
                warnings.append(f"{rel_path}: failed parsing worksheet '{sheet_name}' ({exc})")
                continue

            sheet_data = ws_root.find(f"{{{_XLSX_NS_MAIN}}}sheetData")
            if sheet_data is None:
                continue

            parsed_rows: list[tuple[int, dict[int, Any]]] = []
            max_col_idx = -1
            row_counter = 0

            for row_el in sheet_data.findall(f"{{{_XLSX_NS_MAIN}}}row"):
                row_counter += 1
                r_attr = row_el.attrib.get("r")
                row_num = int(r_attr) if (r_attr and r_attr.isdigit()) else row_counter

                row_cells: dict[int, Any] = {}
                fallback_col = 0
                for c_el in row_el.findall(f"{{{_XLSX_NS_MAIN}}}c"):
                    ref = c_el.attrib.get("r", "")
                    m_ref = _CELL_REF_RE.match(ref)
                    if m_ref:
                        col_idx = _col_letters_to_index(m_ref.group(1))
                        fallback_col = col_idx + 1
                    else:
                        col_idx = fallback_col
                        fallback_col += 1

                    c_type = c_el.attrib.get("t", "")
                    s_attr = c_el.attrib.get("s", "")
                    style_idx = int(s_attr) if s_attr.isdigit() else -1
                    val: Any = None

                    if c_type == "inlineStr":
                        is_el = c_el.find(f"{{{_XLSX_NS_MAIN}}}is")
                        if is_el is not None:
                            val = "".join(
                                t.text for t in is_el.iter(f"{{{_XLSX_NS_MAIN}}}t") if t.text
                            )
                    else:
                        v_el = c_el.find(f"{{{_XLSX_NS_MAIN}}}v")
                        raw_v = v_el.text if (v_el is not None and v_el.text is not None) else None
                        if raw_v is None:
                            val = None
                        elif c_type == "s":
                            si_idx = int(raw_v) if raw_v.isdigit() else -1
                            val = shared_strings[si_idx] if 0 <= si_idx < len(shared_strings) else ""
                        elif c_type == "b":
                            val = "true" if raw_v == "1" else "false"
                        elif c_type in ("str", "e"):
                            val = raw_v
                        else:
                            # Numeric or date serial
                            if style_idx in date_xf_indices:
                                iso = excel_serial_to_iso(raw_v, date_1904=date_1904)
                                if iso is not None:
                                    val = _ExcelDateCell(raw_serial=raw_v, iso_date=iso)
                                else:
                                    val = raw_v
                            else:
                                try:
                                    fval = float(raw_v)
                                    val = int(fval) if fval.is_integer() and "." not in raw_v else fval
                                except ValueError:
                                    val = raw_v

                    if val is not None and str(val).strip() != "":
                        row_cells[col_idx] = val
                        if col_idx > max_col_idx:
                            max_col_idx = col_idx

                if row_cells:
                    parsed_rows.append((row_num, row_cells))

            if not parsed_rows or max_col_idx < 0:
                continue

            # Auto-detect title/metadata preamble rows above the real multi-column header
            preview_rows = [list(rcells.values()) for _, rcells in parsed_rows[:50]]
            header_idx = _detect_preamble_header_index(preview_rows)
            if header_idx > 0:
                skipped_nums = [parsed_rows[i][0] for i in range(header_idx)]
                warnings.append(
                    f"{rel_path} [{sheet_name}]: skipped {header_idx} preamble/banner row(s) {skipped_nums}; "
                    f"using row {parsed_rows[header_idx][0]} as header"
                )

            _, header_cells = parsed_rows[header_idx]
            width = max_col_idx + 1
            headers = [
                str(header_cells.get(c, "")).strip() or f"col_{c + 1}"
                for c in range(width)
            ]

            data_rows: list[tuple[int, list[Any]]] = []
            for row_num, rcells in parsed_rows[header_idx + 1 :]:
                row_vals = [rcells.get(c, None) for c in range(width)]
                if all(_is_null_like(v) for v in row_vals):
                    continue
                data_rows.append((row_num, row_vals))

            results.append((sheet_name, headers, data_rows))

    return results


def _flatten_json_cell(val: Any) -> Any:
    if isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    return val


def parse_json_file(
    path: Path,
    rel_path: str,
    warnings: list[str],
) -> list[tuple[str | None, list[str], list[tuple[int, list[Any]]]]]:
    """Parse JSON lists of records (or dict containing record lists) into tabular datasets."""
    text = _read_text_with_fallback(path, warnings, rel_path)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        warnings.append(f"{rel_path}: invalid JSON ({exc})")
        return []

    def _records_to_table(records: list[dict[str, Any]]) -> tuple[list[str], list[tuple[int, list[Any]]]]:
        headers: list[str] = []
        seen: set[str] = set()
        for rec in records:
            for k in rec.keys():
                ks = str(k)
                if ks not in seen:
                    seen.add(ks)
                    headers.append(ks)
        rows: list[tuple[int, list[Any]]] = []
        for idx, rec in enumerate(records, start=1):
            rows.append((idx, [_flatten_json_cell(rec.get(h)) for h in headers]))
        return headers, rows

    if isinstance(data, list):
        dict_recs = [item for item in data if isinstance(item, dict)]
        if dict_recs:
            if len(dict_recs) != len(data):
                warnings.append(f"{rel_path}: skipped {len(data) - len(dict_recs)} non-object item(s) in JSON array")
            headers, rows = _records_to_table(dict_recs)
            return [(None, headers, rows)]
        if data:
            return [(None, ["value"], [(i, [_flatten_json_cell(v)]) for i, v in enumerate(data, start=1)])]
        return []

    if isinstance(data, dict):
        tables: list[tuple[str | None, list[str], list[tuple[int, list[Any]]]]] = []
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                headers, rows = _records_to_table(v)
                tables.append((str(k), headers, rows))
        if tables:
            return tables
        # Single flat JSON object -> 1-row table
        if data:
            headers = [str(k) for k in data.keys()]
            row = [_flatten_json_cell(data[k]) for k in data.keys()]
            return [(None, headers, [(1, row)])]
    return []


# ---------------------------------------------------------------------------
# Column Inference, Normalization, and SQLite Ledger Writer
# ---------------------------------------------------------------------------


def _col_name_looks_like_date(col_name: str) -> bool:
    low = col_name.lower()
    if low == "date" or low.endswith("_date") or low.endswith("_dt") or low.startswith("date_"):
        return True
    return any(h in low for h in _DATE_COL_HINTS)


def _col_name_looks_like_entity(col_name: str) -> bool:
    low = col_name.lower()
    base = low[:-4] if low.endswith("_raw") else low
    if low in _ENTITY_COL_EXACT or base in _ENTITY_COL_EXACT:
        return True
    if any(ex in low for ex in _ENTITY_COL_EXCLUDE_SUBSTRS):
        return False
    entity_roots = (
        "vendor", "supplier", "payee", "merchant", "contractor",
        "subcontractor", "client", "customer", "company", "entity",
        "counterparty", "organization", "firm", "beneficiary",
    )
    return any(r in low for r in entity_roots)


def _col_name_looks_like_amount(col_name: str) -> bool:
    low = col_name.lower()
    return any(h in low for h in _AMOUNT_COL_HINTS)


def _prepare_normalized_table(
    table_name: str,
    source_file: str,
    sheet_name: str | None,
    raw_headers: list[str],
    raw_rows: list[tuple[int, list[Any]]],
) -> tuple[
    list[tuple[str, str]],            # sqlite_col_defs: [(col_name, sql_type)]
    list[tuple[Any, ...]],            # sqlite_rows
    TableSummary,
    list[tuple[str, str, str]],       # entity_observations: [(raw_val, table, col)]
    list[dict[str, Any]],             # normalized_row_dicts (for near-dup analysis)
]:
    col_names = _dedupe_column_names(raw_headers)
    n_rows = len(raw_rows)
    n_cols = len(col_names)

    sqlite_col_defs: list[tuple[str, str]] = []
    col_summaries: list[ColumnSummary] = []
    transformed_columns: list[list[Any]] = []
    raw_companion_columns: dict[int, list[str | None]] = {}
    entity_cols: list[str] = []

    total_currency_parsed = 0
    total_dates_parsed = 0

    for c_idx, col_name in enumerate(col_names):
        col_vals = [r[1][c_idx] if c_idx < len(r[1]) else None for r in raw_rows]
        non_null_vals = [v for v in col_vals if not _is_null_like(v)]
        non_null_n = len(non_null_vals)
        null_count = n_rows - non_null_n
        null_rate = round((null_count / n_rows), 4) if n_rows > 0 else 0.0

        allow_excel_serial = _col_name_looks_like_date(col_name)

        # Evaluate Date candidacy
        date_hits = 0
        date_dirty_any = False
        has_excel_date_cell = any(isinstance(v, _ExcelDateCell) for v in non_null_vals)
        for v in non_null_vals:
            iso, dirty = parse_date_value(v, allow_excel_serial=allow_excel_serial)
            if iso is not None:
                date_hits += 1
                if dirty:
                    date_dirty_any = True

        # Evaluate Numeric/Currency candidacy
        num_hits = 0
        currency_hits = 0
        float_hits = 0
        num_dirty_any = False
        for v in non_null_vals:
            pval, dirty, kind = parse_money_or_number(v)
            if kind in ("currency", "float", "int"):
                num_hits += 1
                if kind == "currency":
                    currency_hits += 1
                if kind == "float":
                    float_hits += 1
                if dirty:
                    num_dirty_any = True

        # Decide column semantic & SQLite type
        semantic_type = "text"
        sql_type = "TEXT"
        if non_null_n > 0:
            date_ratio = date_hits / non_null_n
            num_ratio = num_hits / non_null_n
            if (has_excel_date_cell or date_ratio >= 0.6) and currency_hits == 0 and date_hits >= 1:
                semantic_type = "date"
                sql_type = "TEXT"
            elif num_ratio >= 0.6 and num_hits >= 1:
                if currency_hits > 0:
                    semantic_type = "currency"
                    sql_type = "REAL"
                elif float_hits > 0:
                    semantic_type = "float"
                    sql_type = "REAL"
                else:
                    semantic_type = "integer"
                    sql_type = "INTEGER"

        # Normalize column values
        norm_col: list[Any] = []
        raw_col: list[str | None] = []
        parse_failures = 0
        col_currency_parsed = 0
        col_dates_parsed = 0
        needs_raw = False

        for v in col_vals:
            if isinstance(v, _ExcelDateCell):
                raw_str: str | None = v.raw_serial
            elif _is_null_like(v):
                raw_str = None
            else:
                raw_str = str(v)

            if _is_null_like(v):
                norm_col.append(None)
                raw_col.append(None)
                continue

            if semantic_type == "date":
                iso, dirty = parse_date_value(v, allow_excel_serial=allow_excel_serial)
                if iso is not None:
                    norm_col.append(iso)
                    col_dates_parsed += 1
                    if dirty:
                        needs_raw = True
                else:
                    norm_col.append(None)
                    parse_failures += 1
                    needs_raw = True
                raw_col.append(raw_str)
            elif semantic_type in ("currency", "float", "integer"):
                pval, dirty, kind = parse_money_or_number(v)
                if kind in ("currency", "float", "int") and pval is not None:
                    if sql_type == "REAL":
                        norm_col.append(float(pval))
                    else:
                        norm_col.append(int(pval))
                    if kind == "currency" or semantic_type == "currency":
                        col_currency_parsed += 1
                    if dirty:
                        needs_raw = True
                else:
                    norm_col.append(None)
                    parse_failures += 1
                    needs_raw = True
                raw_col.append(raw_str)
            else:
                norm_col.append(raw_str.strip() if raw_str is not None else None)
                raw_col.append(raw_str)

        if semantic_type == "text" and _col_name_looks_like_entity(col_name):
            # Confirm column actually holds non-numeric entity-like strings
            str_samples = [v for v in norm_col if isinstance(v, str) and any(ch.isalpha() for ch in v)]
            if str_samples:
                entity_cols.append(col_name)

        total_currency_parsed += col_currency_parsed
        total_dates_parsed += col_dates_parsed

        sqlite_col_defs.append((col_name, sql_type))
        transformed_columns.append(norm_col)

        raw_col_name = f"{col_name}_raw"
        if needs_raw and raw_col_name not in col_names:
            sqlite_col_defs.append((raw_col_name, "TEXT"))
            raw_companion_columns[c_idx] = raw_col
            has_raw = True
        else:
            has_raw = False

        col_summaries.append(
            ColumnSummary(
                name=col_name,
                sql_type=sql_type,
                semantic_type=semantic_type,
                null_count=null_count,
                null_rate=null_rate,
                currency_parsed=col_currency_parsed,
                date_parsed=col_dates_parsed,
                parse_failures=parse_failures,
                has_raw_column=has_raw,
            )
        )

    # Provenance columns on every row
    sqlite_col_defs.append(("_source_file", "TEXT"))
    sqlite_col_defs.append(("_source_row", "INTEGER"))

    # Assemble rows, compute exact duplicates, and collect entity observations
    sqlite_rows: list[tuple[Any, ...]] = []
    entity_observations: list[tuple[str, str, str]] = []
    normalized_row_dicts: list[dict[str, Any]] = []
    business_row_counter: Counter[tuple[Any, ...]] = Counter()

    for r_idx in range(n_rows):
        source_row_num = raw_rows[r_idx][0]
        row_out: list[Any] = []
        business_key: list[Any] = []
        row_dict: dict[str, Any] = {"_source_row": source_row_num}

        for c_idx, col_name in enumerate(col_names):
            val = transformed_columns[c_idx][r_idx]
            row_out.append(val)
            business_key.append(val)
            row_dict[col_name] = val
            if c_idx in raw_companion_columns:
                row_out.append(raw_companion_columns[c_idx][r_idx])
            if col_name in entity_cols and isinstance(val, str) and val.strip():
                entity_observations.append((val.strip(), table_name, col_name))

        row_out.append(source_file)
        row_out.append(source_row_num)
        sqlite_rows.append(tuple(row_out))
        business_row_counter[tuple(business_key)] += 1
        normalized_row_dicts.append(row_dict)

    exact_duplicate_rows = sum(cnt - 1 for cnt in business_row_counter.values() if cnt > 1)

    summary = TableSummary(
        table_name=table_name,
        source_file=source_file,
        sheet_name=sheet_name,
        row_count=n_rows,
        columns=col_summaries,
        null_rates={c.name: c.null_rate for c in col_summaries},
        currency_parse_count=total_currency_parsed,
        date_parse_count=total_dates_parsed,
        exact_duplicate_rows=exact_duplicate_rows,
        near_duplicate_candidates=0,  # populated after entity clustering
        entity_columns=entity_cols,
    )
    return sqlite_col_defs, sqlite_rows, summary, entity_observations, normalized_row_dicts


def _compute_near_duplicate_candidates(
    summary: TableSummary,
    row_dicts: list[dict[str, Any]],
    variant_to_cluster: dict[str, str],
) -> int:
    """Count near-duplicate candidate rows (e.g., same entity cluster + same non-zero amount)."""
    if not row_dicts or len(row_dicts) < 2:
        return 0

    entity_col = summary.entity_columns[0] if summary.entity_columns else None
    amount_cols = [
        c.name
        for c in summary.columns
        if c.semantic_type in ("currency", "float", "integer") and _col_name_looks_like_amount(c.name)
    ]
    if not amount_cols:
        amount_cols = [c.name for c in summary.columns if c.semantic_type == "currency"]
    amount_col = amount_cols[0] if amount_cols else None

    if entity_col and amount_col:
        groups: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
        for rd in row_dicts:
            raw_ent = rd.get(entity_col)
            amt = rd.get(amount_col)
            if not raw_ent or amt is None:
                continue
            try:
                f_amt = round(float(amt), 2)
            except (TypeError, ValueError):
                continue
            if f_amt == 0.0:
                continue
            cid = variant_to_cluster.get(str(raw_ent).strip(), str(raw_ent).strip().lower())
            groups[(cid, f_amt)].append(rd)
        near_dups = 0
        for grp in groups.values():
            if len(grp) > 1:
                near_dups += len(grp) - 1
        return max(0, near_dups - summary.exact_duplicate_rows)

    return 0


def _write_table_to_ledger(
    conn: sqlite3.Connection,
    table_name: str,
    col_defs: list[tuple[str, str]],
    rows: list[tuple[Any, ...]],
    summary: TableSummary,
) -> None:
    cols_sql = ", ".join(f'"{c}" {t}' for c, t in col_defs)
    conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    conn.execute(f'CREATE TABLE "{table_name}" ({cols_sql})')

    if rows:
        placeholders = ", ".join("?" for _ in col_defs)
        col_names_sql = ", ".join(f'"{c}"' for c, _ in col_defs)
        conn.executemany(
            f'INSERT INTO "{table_name}" ({col_names_sql}) VALUES ({placeholders})',
            rows,
        )

    # Helpful indexes
    conn.execute(
        f'CREATE INDEX IF NOT EXISTS "idx_{table_name}__source_file" ON "{table_name}" ("_source_file")'
    )
    indexed_cols: set[str] = {"_source_file"}
    for cs in summary.columns:
        should_index = (
            cs.semantic_type == "date"
            or cs.name in summary.entity_columns
            or cs.name == "id"
            or cs.name.endswith("_id")
            or cs.name.endswith("_number")
            or cs.name.endswith("_no")
        )
        if should_index and cs.name not in indexed_cols:
            indexed_cols.add(cs.name)
            conn.execute(
                f'CREATE INDEX IF NOT EXISTS "idx_{table_name}_{cs.name}" ON "{table_name}" ("{cs.name}")'
            )


# ---------------------------------------------------------------------------
# Document Parsers (PDF + OCR Fallback, DOCX stdlib XML, TXT/MD)
# ---------------------------------------------------------------------------


def _get_pdf_page_count(pdf_path: Path) -> int | None:
    pdfinfo = shutil.which("pdfinfo")
    if not pdfinfo:
        return None
    try:
        proc = subprocess.run(
            [pdfinfo, str(pdf_path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode == 0:
            m = re.search(r"(?mi)^Pages:\s*(\d+)\s*$", proc.stdout)
            if m:
                return int(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _ocr_pdf_page(pdf_path: Path, page_num: int) -> tuple[str | None, str | None]:
    """Render a single 1-indexed PDF page via `pdftoppm` and OCR via `tesseract`."""
    pdftoppm = shutil.which("pdftoppm")
    tesseract = shutil.which("tesseract")
    if not pdftoppm or not tesseract:
        return None, "pdftoppm or tesseract not installed"

    with tempfile.TemporaryDirectory(prefix="harness_ocr_") as tmpdir:
        prefix = Path(tmpdir) / "page"
        try:
            proc_ppm = subprocess.run(
                [pdftoppm, "-png", "-r", "200", "-f", str(page_num), "-l", str(page_num), str(pdf_path), str(prefix)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc_ppm.returncode != 0:
                return None, f"pdftoppm failed (rc={proc_ppm.returncode}): {proc_ppm.stderr.strip()}"

            pngs = sorted(Path(tmpdir).glob("page*.png"))
            if not pngs:
                return None, "pdftoppm produced no PNG output"

            proc_ocr = subprocess.run(
                [tesseract, str(pngs[0]), "stdout", "-l", "eng", "--psm", "3"],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc_ocr.returncode != 0:
                return None, f"tesseract failed (rc={proc_ocr.returncode}): {proc_ocr.stderr.strip()}"

            return proc_ocr.stdout.strip(), None
        except (OSError, subprocess.SubprocessError) as exc:
            return None, str(exc)


def parse_pdf_document(
    path: Path,
    doc_id: str,
    rel_path: str,
    *,
    ocr_scanned_pdfs: bool,
    warnings: list[str],
    min_chars_for_ocr: int = 40,
) -> list[PageRecord]:
    """Extract 1-indexed pages from a PDF via `pdftotext`, with per-page OCR fallback."""
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        warnings.append(f"{rel_path}: pdftotext not found; skipping PDF extraction")
        return []

    page_count = _get_pdf_page_count(path)
    pages: list[PageRecord] = []

    if page_count is None:
        # Fallback: extract entire PDF and split on form feed
        try:
            proc = subprocess.run(
                [pdftotext, str(path), "-"],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                warnings.append(f"{rel_path}: pdftotext failed ({proc.stderr.strip()})")
                return []
            raw_pages = proc.stdout.split("\f")
            if raw_pages and raw_pages[-1].strip() == "" and len(raw_pages) > 1:
                raw_pages = raw_pages[:-1]
            page_count = max(1, len(raw_pages))
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"{rel_path}: pdftotext error ({exc})")
            return []

    ocr_missing_warned = False
    for pno in range(1, page_count + 1):
        try:
            proc = subprocess.run(
                [pdftotext, "-f", str(pno), "-l", str(pno), str(path), "-"],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            text = proc.stdout.replace("\f", "").strip() if proc.returncode == 0 else ""
            if proc.returncode != 0:
                warnings.append(f"{rel_path} p.{pno}: pdftotext rc={proc.returncode}")
        except (OSError, subprocess.SubprocessError) as exc:
            warnings.append(f"{rel_path} p.{pno}: pdftotext error ({exc})")
            text = ""

        ocr_used = False
        if len(text) < min_chars_for_ocr and ocr_scanned_pdfs:
            ocr_text, ocr_err = _ocr_pdf_page(path, pno)
            if ocr_err:
                if not ocr_missing_warned:
                    warnings.append(f"{rel_path} p.{pno}: OCR fallback skipped/failed ({ocr_err})")
                    ocr_missing_warned = True
            elif ocr_text and len(ocr_text) > len(text):
                text = ocr_text
                ocr_used = True

        pages.append(
            PageRecord(
                doc_id=doc_id,
                source_file=rel_path,
                page_number=pno,
                text=text,
                ocr_used=ocr_used,
            )
        )

    return pages


def _extract_docx_paragraph(p_el: ET.Element) -> tuple[str, bool, bool]:
    """Return `(text, has_page_break, is_major_heading)` for a `<w:p>` element."""
    w = f"{{{_DOCX_NS_W}}}"
    is_major_heading = False
    p_pr = p_el.find(f"{w}pPr")
    if p_pr is not None:
        p_style = p_pr.find(f"{w}pStyle")
        if p_style is not None:
            sval = (p_style.attrib.get(f"{w}val") or "").lower().replace(" ", "")
            if sval in ("heading1", "title"):
                is_major_heading = True

    parts: list[str] = []
    has_page_break = False

    for elem in p_el.iter():
        tag = elem.tag
        if tag == f"{w}t" and elem.text:
            parts.append(elem.text)
        elif tag == f"{w}tab":
            parts.append("\t")
        elif tag == f"{w}br":
            if elem.attrib.get(f"{w}type") == "page":
                has_page_break = True
            else:
                parts.append("\n")
        elif tag == f"{w}cr":
            parts.append("\n")

    return "".join(parts).strip(), has_page_break, is_major_heading


def _extract_docx_table(tbl_el: ET.Element) -> str:
    """Render a `<w:tbl>` element into clean pipe-delimited lines."""
    w = f"{{{_DOCX_NS_W}}}"
    row_lines: list[str] = []
    for tr in tbl_el.findall(f"{w}tr"):
        cells: list[str] = []
        for tc in tr.findall(f"{w}tc"):
            cell_paras: list[str] = []
            for p in tc.findall(f"{w}p"):
                ptxt, _, _ = _extract_docx_paragraph(p)
                if ptxt:
                    cell_paras.append(ptxt)
            cells.append(" ".join(cell_paras).strip())
        if any(cells):
            row_lines.append(" | ".join(cells))
    return "\n".join(row_lines)


def parse_docx_document(
    path: Path,
    doc_id: str,
    rel_path: str,
    warnings: list[str],
    max_chars_per_page: int = 3500,
) -> list[PageRecord]:
    """Extract paragraphs and tables from `.docx` into 1-indexed logical pages using stdlib."""
    try:
        zf = zipfile.ZipFile(path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        warnings.append(f"{rel_path}: failed to open docx zip ({exc})")
        return []

    with zf:
        if "word/document.xml" not in zf.namelist():
            warnings.append(f"{rel_path}: missing word/document.xml")
            return []
        try:
            root = ET.fromstring(zf.read("word/document.xml"))
        except ET.ParseError as exc:
            warnings.append(f"{rel_path}: failed parsing word/document.xml ({exc})")
            return []

    w = f"{{{_DOCX_NS_W}}}"
    body = root.find(f"{w}body")
    if body is None:
        return []

    # Collect ordered blocks: (text, break_before, break_after)
    blocks: list[tuple[str, bool, bool]] = []
    explicit_breaks = False

    for child in body:
        if child.tag == f"{w}p":
            txt, has_pb, is_h1 = _extract_docx_paragraph(child)
            if has_pb:
                explicit_breaks = True
            if txt or has_pb:
                blocks.append((txt, is_h1, has_pb))
        elif child.tag == f"{w}tbl":
            tbl_txt = _extract_docx_table(child)
            if tbl_txt:
                blocks.append((tbl_txt, False, False))

    if not blocks:
        return [PageRecord(doc_id=doc_id, source_file=rel_path, page_number=1, text="", ocr_used=False)]

    # Paginate cleanly into 1-indexed pages
    page_chunks: list[list[str]] = [[]]
    current_len = 0

    for txt, is_h1, has_pb in blocks:
        if explicit_breaks:
            if txt:
                page_chunks[-1].append(txt)
            if has_pb:
                page_chunks.append([])
        else:
            if is_h1 and page_chunks[-1] and current_len >= 400:
                page_chunks.append([])
                current_len = 0
            elif current_len > 0 and current_len + len(txt) > max_chars_per_page:
                page_chunks.append([])
                current_len = 0
            if txt:
                page_chunks[-1].append(txt)
                current_len += len(txt) + 2

    # Drop empty trailing page caused by terminal page break
    while len(page_chunks) > 1 and not page_chunks[-1]:
        page_chunks.pop()

    pages: list[PageRecord] = []
    for pno, chunk in enumerate(page_chunks, start=1):
        page_text = "\n\n".join(chunk).strip()
        pages.append(
            PageRecord(
                doc_id=doc_id,
                source_file=rel_path,
                page_number=pno,
                text=page_text,
                ocr_used=False,
            )
        )
    return pages


def parse_text_document(
    path: Path,
    doc_id: str,
    rel_path: str,
    warnings: list[str],
    max_chars_per_page: int = 3500,
) -> list[PageRecord]:
    """Extract `.txt` or `.md` into 1-indexed pages (splitting on form-feed or headings/chunks)."""
    text = _read_text_with_fallback(path, warnings, rel_path)
    if "\f" in text:
        raw_pages = [p.strip() for p in text.split("\f")]
        if len(raw_pages) > 1 and raw_pages[-1] == "":
            raw_pages = raw_pages[:-1]
        return [
            PageRecord(doc_id=doc_id, source_file=rel_path, page_number=i, text=p, ocr_used=False)
            for i, p in enumerate(raw_pages, start=1)
        ]

    stripped = text.strip()
    if len(stripped) <= max_chars_per_page:
        return [
            PageRecord(doc_id=doc_id, source_file=rel_path, page_number=1, text=stripped, ocr_used=False)
        ]

    # Split long text/markdown along top-level headings or blank-line paragraphs
    paragraphs = re.split(r"\n\s*\n", stripped)
    chunks: list[list[str]] = [[]]
    cur_len = 0
    for para in paragraphs:
        is_h1 = para.lstrip().startswith("# ")
        if (is_h1 and cur_len >= 400) or (cur_len > 0 and cur_len + len(para) > max_chars_per_page):
            chunks.append([])
            cur_len = 0
        chunks[-1].append(para)
        cur_len += len(para) + 2

    return [
        PageRecord(
            doc_id=doc_id,
            source_file=rel_path,
            page_number=i,
            text="\n\n".join(ch).strip(),
            ocr_used=False,
        )
        for i, ch in enumerate(chunks, start=1)
    ]


# ---------------------------------------------------------------------------
# Document SQLite FTS5 Store & Query Helpers
# ---------------------------------------------------------------------------


def _init_documents_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(
        """
        DROP TABLE IF EXISTS document_pages_fts;
        DROP TABLE IF EXISTS document_pages;
        DROP TABLE IF EXISTS documents;

        CREATE TABLE documents (
            doc_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            source_file TEXT NOT NULL,
            file_type TEXT NOT NULL,
            page_count INTEGER NOT NULL,
            total_chars INTEGER NOT NULL,
            ocr_page_count INTEGER NOT NULL DEFAULT 0,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE document_pages (
            doc_id TEXT NOT NULL,
            source_file TEXT NOT NULL,
            page_number INTEGER NOT NULL,
            text TEXT NOT NULL,
            ocr_used INTEGER NOT NULL DEFAULT 0,
            char_count INTEGER NOT NULL,
            word_count INTEGER NOT NULL,
            PRIMARY KEY (doc_id, page_number)
        );

        CREATE INDEX idx_document_pages_source ON document_pages(source_file, page_number);

        CREATE VIRTUAL TABLE document_pages_fts USING fts5(
            doc_id UNINDEXED,
            source_file UNINDEXED,
            page_number UNINDEXED,
            ocr_used UNINDEXED,
            char_count UNINDEXED,
            text
        );
        """
    )
    conn.commit()


def _sanitize_fts_query(query: str) -> str:
    q = query.strip()
    if not q:
        return '""'
    # If caller passed an explicit quoted phrase, preserve it
    if len(q) >= 2 and q.startswith('"') and q.endswith('"'):
        return q
    tokens = re.findall(r"[A-Za-z0-9_]+", q)
    if not tokens:
        return f'"{q.replace(chr(34), "")}"'
    return " ".join(f'"{t}"' for t in tokens)


def search_documents(
    documents_db_path: str | Path,
    query: str,
    *,
    doc_id: str | None = None,
    exact_phrase: bool = False,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Search across all ingested documents in `documents.sqlite` using FTS5."""
    conn = sqlite3.connect(str(documents_db_path))
    conn.row_factory = sqlite3.Row
    try:
        if exact_phrase:
            clean = query.strip().replace('"', '""')
            fts_q = f'"{clean}"'
        else:
            fts_q = _sanitize_fts_query(query)

        sql = """
            SELECT
                doc_id,
                source_file,
                CAST(page_number AS INTEGER) AS page_number,
                CAST(ocr_used AS INTEGER) AS ocr_used,
                CAST(char_count AS INTEGER) AS char_count,
                snippet(document_pages_fts, 5, '[', ']', ' ... ', 28) AS snippet,
                bm25(document_pages_fts) AS bm25_score,
                text
            FROM document_pages_fts
            WHERE document_pages_fts MATCH ?
        """
        params: list[Any] = [fts_q]
        if doc_id is not None:
            sql += " AND doc_id = ?"
            params.append(doc_id)
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(limit)

        rows = conn.execute(sql, params).fetchall()
        results: list[dict[str, Any]] = []
        for r in rows:
            results.append(
                {
                    "doc_id": r["doc_id"],
                    "source_file": r["source_file"],
                    "page_number": int(r["page_number"]),
                    "ocr_used": bool(r["ocr_used"]),
                    "char_count": int(r["char_count"]),
                    "snippet": r["snippet"],
                    "bm25_score": float(r["bm25_score"]),
                    "text": r["text"],
                }
            )
        return results
    finally:
        conn.close()


def read_document_page(
    documents_db_path: str | Path,
    doc_id: str,
    page_number: int,
) -> dict[str, Any] | None:
    """Fetch exact verbatim 1-indexed page text and metadata from `documents.sqlite`."""
    conn = sqlite3.connect(str(documents_db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT doc_id, source_file, page_number, text, ocr_used, char_count, word_count
            FROM document_pages
            WHERE doc_id = ? AND page_number = ?
            """,
            (doc_id, int(page_number)),
        ).fetchone()
        if row is None:
            return None
        return {
            "doc_id": row["doc_id"],
            "source_file": row["source_file"],
            "page_number": int(row["page_number"]),
            "text": row["text"],
            "ocr_used": bool(row["ocr_used"]),
            "char_count": int(row["char_count"]),
            "word_count": int(row["word_count"]),
        }
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Folder Walker & Main Entry Point: `ingest_folder`
# ---------------------------------------------------------------------------


def _walk_input_files(input_dir: Path) -> list[Path]:
    """Recursively collect non-hidden files in deterministic sorted order."""
    collected: list[Path] = []
    for root, dirs, files in os.walk(input_dir):
        # Prune hidden and build/VCS directories in-place
        dirs[:] = sorted(
            d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS
        )
        for fname in sorted(files):
            if fname.startswith(".") or fname.startswith("~$"):
                continue
            collected.append(Path(root) / fname)
    return collected


def _choose_table_name(
    file_stem: str,
    sheet_name: str | None,
    is_multi_sheet: bool,
    used_tables: set[str],
) -> str:
    stem_clean = sanitize_identifier(file_stem, fallback="table", prefix_digit="t_")
    if sheet_name is None:
        return _make_unique_name(stem_clean, used_tables)

    sheet_clean = sanitize_identifier(sheet_name, fallback="sheet", prefix_digit="t_")
    generic_sheet = bool(re.match(r"^sheet\d*$", sheet_clean))

    if generic_sheet:
        base = f"{stem_clean}_{sheet_clean}" if is_multi_sheet else stem_clean
    elif sheet_clean not in used_tables:
        base = sheet_clean
    else:
        base = f"{stem_clean}_{sheet_clean}"
    return _make_unique_name(base, used_tables)


def ingest_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    ocr_scanned_pdfs: bool = True,
) -> IngestReport:
    """Ingest any messy folder of tabular + document files into SQLite + Document Tree + X-Ray.

    Produces:
      - `<output_dir>/ingested_ledger.sqlite`
      - `<output_dir>/documents.sqlite`
      - `<output_dir>/documents_pages.json`
      - `<output_dir>/ingest_manifest.json`
    """
    in_path = Path(input_dir).resolve()
    out_path = Path(output_dir).resolve()
    if not in_path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {in_path}")
    out_path.mkdir(parents=True, exist_ok=True)

    ledger_db_path = out_path / "ingested_ledger.sqlite"
    documents_db_path = out_path / "documents.sqlite"
    documents_pages_path = out_path / "documents_pages.json"
    manifest_path = out_path / "ingest_manifest.json"

    warnings: list[str] = []
    files_ingested: list[dict[str, Any]] = []
    table_summaries: list[TableSummary] = []
    table_row_dicts_map: dict[str, list[dict[str, Any]]] = {}
    all_entity_observations: list[tuple[str, str, str]] = []

    doc_summaries: list[DocumentSummary] = []
    all_doc_records: list[dict[str, Any]] = []
    all_flat_pages: list[dict[str, Any]] = []

    used_table_names: set[str] = {"_entity_clusters", "_ingest_tables"}
    used_doc_ids: set[str] = set()

    # Initialize ledger SQLite DB (clean rebuild for deterministic re-runs)
    if ledger_db_path.exists():
        ledger_db_path.unlink()
    ledger_conn = sqlite3.connect(str(ledger_db_path))
    ledger_conn.execute("PRAGMA journal_mode=WAL;")
    ledger_conn.execute("PRAGMA synchronous=NORMAL;")

    # Initialize documents SQLite DB
    if documents_db_path.exists():
        documents_db_path.unlink()
    docs_conn = sqlite3.connect(str(documents_db_path))
    _init_documents_db(docs_conn)

    all_files = _walk_input_files(in_path)
    skipped_count = 0

    try:
        for fpath in all_files:
            # Skip output files if output_dir happens to be inside input_dir
            try:
                fpath.resolve().relative_to(out_path)
                continue
            except ValueError:
                pass

            rel_path = fpath.relative_to(in_path).as_posix()
            ext = fpath.suffix.lower()
            size_bytes = fpath.stat().st_size if fpath.exists() else 0
            file_warnings_before = len(warnings)

            if ext in TABULAR_EXTS:
                if ext in (".csv", ".tsv"):
                    datasets = parse_delimited_file(fpath, rel_path, warnings)
                elif ext == ".xlsx":
                    datasets = parse_xlsx_file(fpath, rel_path, warnings)
                else:
                    datasets = parse_json_file(fpath, rel_path, warnings)

                created_tables: list[str] = []
                is_multi = len(datasets) > 1
                for sheet_name, headers, raw_rows in datasets:
                    if not headers:
                        continue
                    tname = _choose_table_name(fpath.stem, sheet_name, is_multi, used_table_names)
                    col_defs, sq_rows, summary, ent_obs, row_dicts = _prepare_normalized_table(
                        table_name=tname,
                        source_file=rel_path,
                        sheet_name=sheet_name,
                        raw_headers=headers,
                        raw_rows=raw_rows,
                    )
                    _write_table_to_ledger(ledger_conn, tname, col_defs, sq_rows, summary)
                    table_summaries.append(summary)
                    table_row_dicts_map[tname] = row_dicts
                    all_entity_observations.extend(ent_obs)
                    created_tables.append(tname)

                files_ingested.append(
                    {
                        "source_file": rel_path,
                        "file_type": ext.lstrip("."),
                        "category": "tabular",
                        "size_bytes": size_bytes,
                        "tables": created_tables,
                        "status": "ingested" if created_tables else "empty",
                        "warnings": warnings[file_warnings_before:],
                    }
                )

            elif ext in DOCUMENT_EXTS:
                raw_doc_id = sanitize_identifier(fpath.stem, fallback="doc", prefix_digit="d_")
                doc_id = _make_unique_name(raw_doc_id, used_doc_ids)

                if ext == ".pdf":
                    pages = parse_pdf_document(
                        fpath,
                        doc_id,
                        rel_path,
                        ocr_scanned_pdfs=ocr_scanned_pdfs,
                        warnings=warnings,
                    )
                elif ext == ".docx":
                    pages = parse_docx_document(fpath, doc_id, rel_path, warnings)
                else:
                    pages = parse_text_document(fpath, doc_id, rel_path, warnings)

                ocr_pages = [p.page_number for p in pages if p.ocr_used]
                total_chars = sum(p.char_count for p in pages)
                ds = DocumentSummary(
                    doc_id=doc_id,
                    title=fpath.stem,
                    source_file=rel_path,
                    file_type=ext.lstrip("."),
                    page_count=len(pages),
                    total_chars=total_chars,
                    ocr_pages=ocr_pages,
                    ocr_used=bool(ocr_pages),
                )
                doc_summaries.append(ds)

                docs_conn.execute(
                    """
                    INSERT INTO documents
                        (doc_id, title, source_file, file_type, page_count, total_chars, ocr_page_count, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ds.doc_id,
                        ds.title,
                        ds.source_file,
                        ds.file_type,
                        ds.page_count,
                        ds.total_chars,
                        len(ds.ocr_pages),
                        json.dumps({"ocr_pages": ds.ocr_pages, "size_bytes": size_bytes}),
                    ),
                )
                docs_conn.executemany(
                    """
                    INSERT INTO document_pages
                        (doc_id, source_file, page_number, text, ocr_used, char_count, word_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            p.doc_id,
                            p.source_file,
                            p.page_number,
                            p.text,
                            1 if p.ocr_used else 0,
                            p.char_count,
                            p.word_count,
                        )
                        for p in pages
                    ],
                )
                docs_conn.executemany(
                    """
                    INSERT INTO document_pages_fts
                        (doc_id, source_file, page_number, ocr_used, char_count, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            p.doc_id,
                            p.source_file,
                            p.page_number,
                            1 if p.ocr_used else 0,
                            p.char_count,
                            p.text,
                        )
                        for p in pages
                    ],
                )

                page_dicts = [p.to_dict() for p in pages]
                all_doc_records.append(
                    {
                        **ds.to_dict(),
                        "pages": page_dicts,
                    }
                )
                all_flat_pages.extend(page_dicts)

                files_ingested.append(
                    {
                        "source_file": rel_path,
                        "file_type": ext.lstrip("."),
                        "category": "document",
                        "size_bytes": size_bytes,
                        "doc_id": doc_id,
                        "page_count": len(pages),
                        "ocr_pages": ocr_pages,
                        "status": "ingested" if pages else "empty",
                        "warnings": warnings[file_warnings_before:],
                    }
                )
            else:
                skipped_count += 1
                files_ingested.append(
                    {
                        "source_file": rel_path,
                        "file_type": ext.lstrip(".") or "unknown",
                        "category": "skipped",
                        "size_bytes": size_bytes,
                        "status": "skipped",
                        "warnings": [],
                    }
                )

        # Build Vendor / Entity Normalization Table (`_entity_clusters`)
        cluster_rows, cluster_summaries = cluster_entities(all_entity_observations)
        variant_to_cluster = {row["raw_variant"]: row["cluster_id"] for row in cluster_rows}

        ledger_conn.executescript(
            """
            DROP TABLE IF EXISTS _entity_clusters;
            CREATE TABLE _entity_clusters (
                cluster_id TEXT NOT NULL,
                canonical_name TEXT NOT NULL,
                normalized_key TEXT NOT NULL,
                raw_variant TEXT NOT NULL,
                occurrence_count INTEGER NOT NULL,
                variant_count INTEGER NOT NULL,
                similarity REAL NOT NULL,
                source_tables TEXT NOT NULL,
                source_columns TEXT NOT NULL,
                PRIMARY KEY (cluster_id, raw_variant)
            );
            CREATE INDEX idx_entity_clusters_raw ON _entity_clusters(raw_variant);
            CREATE INDEX idx_entity_clusters_cluster ON _entity_clusters(cluster_id);
            CREATE INDEX idx_entity_clusters_canonical ON _entity_clusters(canonical_name);

            DROP TABLE IF EXISTS _ingest_tables;
            CREATE TABLE _ingest_tables (
                table_name TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                sheet_name TEXT,
                row_count INTEGER NOT NULL,
                entity_columns TEXT NOT NULL
            );
            """
        )

        if cluster_rows:
            ledger_conn.executemany(
                """
                INSERT INTO _entity_clusters
                    (cluster_id, canonical_name, normalized_key, raw_variant,
                     occurrence_count, variant_count, similarity, source_tables, source_columns)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["cluster_id"],
                        r["canonical_name"],
                        r["normalized_key"],
                        r["raw_variant"],
                        r["occurrence_count"],
                        r["variant_count"],
                        r["similarity"],
                        r["source_tables"],
                        r["source_columns"],
                    )
                    for r in cluster_rows
                ],
            )

        # Populate near-duplicate candidates using entity clusters + record table catalog
        for ts in table_summaries:
            ts.near_duplicate_candidates = _compute_near_duplicate_candidates(
                ts,
                table_row_dicts_map.get(ts.table_name, []),
                variant_to_cluster,
            )
            ledger_conn.execute(
                """
                INSERT INTO _ingest_tables (table_name, source_file, sheet_name, row_count, entity_columns)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    ts.table_name,
                    ts.source_file,
                    ts.sheet_name,
                    ts.row_count,
                    json.dumps(ts.entity_columns),
                ),
            )

        ledger_conn.commit()
        docs_conn.commit()
    finally:
        ledger_conn.close()
        docs_conn.close()

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Write documents_pages.json (multi-document + flat 1-indexed pages list)
    docs_json_payload = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        "input_dir": str(in_path),
        "document_count": len(doc_summaries),
        "total_pages": len(all_flat_pages),
        "ocr_pages": sum(len(d.ocr_pages) for d in doc_summaries),
        "documents": all_doc_records,
        "pages": all_flat_pages,
    }
    documents_pages_path.write_text(
        json.dumps(docs_json_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Aggregate stats for Data Quality X-Ray
    stats = {
        "total_files_scanned": len(files_ingested),
        "files_ingested": sum(1 for f in files_ingested if f["status"] == "ingested"),
        "tabular_files": sum(1 for f in files_ingested if f["category"] == "tabular"),
        "document_files": sum(1 for f in files_ingested if f["category"] == "document"),
        "skipped_files": skipped_count,
        "table_count": len(table_summaries),
        "total_rows": sum(t.row_count for t in table_summaries),
        "document_count": len(doc_summaries),
        "total_pages": len(all_flat_pages),
        "ocr_pages": sum(len(d.ocr_pages) for d in doc_summaries),
        "entity_cluster_count": len(cluster_summaries),
        "multi_variant_cluster_count": sum(1 for c in cluster_summaries if c.variant_count > 1),
        "total_currency_parsed": sum(t.currency_parse_count for t in table_summaries),
        "total_dates_parsed": sum(t.date_parse_count for t in table_summaries),
        "total_exact_duplicate_rows": sum(t.exact_duplicate_rows for t in table_summaries),
        "total_near_duplicate_candidates": sum(t.near_duplicate_candidates for t in table_summaries),
        "warning_count": len(warnings),
    }

    report = IngestReport(
        input_dir=str(in_path),
        output_dir=str(out_path),
        ledger_db_path=str(ledger_db_path),
        documents_db_path=str(documents_db_path),
        documents_pages_path=str(documents_pages_path),
        manifest_path=str(manifest_path),
        files_ingested=files_ingested,
        tables=table_summaries,
        documents=doc_summaries,
        entity_clusters=cluster_summaries,
        warnings=warnings,
        stats=stats,
    )

    manifest_payload = {
        "schema_version": "1.0",
        "generated_at": generated_at,
        **report.to_dict(),
    }
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness.ingest",
        description="Universal Messy-Folder Ingester -> SQLite Ledger + FTS5 Document Tree + Data Quality X-Ray",
    )
    parser.add_argument("input_dir", help="Messy folder containing PDFs, XLSX, CSV/TSV, DOCX, JSON, TXT/MD")
    parser.add_argument("output_dir", help="Destination folder for SQLite DBs, documents_pages.json, and manifest")
    parser.add_argument("--no-ocr", action="store_true", help="Disable pdftoppm + tesseract OCR fallback on scanned PDFs")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON report to stdout")
    args = parser.parse_args(argv)

    report = ingest_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        ocr_scanned_pdfs=not args.no_ocr,
    )

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        s = report.stats
        print(f"Ingested {s['files_ingested']}/{s['total_files_scanned']} files from {report.input_dir}")
        print(f"  Ledger DB   : {report.ledger_db_path} ({s['table_count']} tables, {s['total_rows']} rows)")
        print(f"  Documents DB: {report.documents_db_path} ({s['document_count']} docs, {s['total_pages']} pages, {s['ocr_pages']} OCR)")
        print(f"  Entity Clust: {s['entity_cluster_count']} total ({s['multi_variant_cluster_count']} multi-variant)")
        print(f"  Data Quality: {s['total_currency_parsed']} currency, {s['total_dates_parsed']} dates, "
              f"{s['total_exact_duplicate_rows']} exact dups, {s['total_near_duplicate_candidates']} near-dup candidates")
        print(f"  Manifest    : {report.manifest_path} ({s['warning_count']} warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
