"""Declarative Rulebook Audit Engine (100% Domain-General, DidItHappen Core).

Works on ANY SQLite ledger + indexed PDF/document corpus (construction GMP,
CRE lease/CAM, municipal procurement, dealership expenses, vendor AP, etc.).

Zero required third-party dependencies (Python stdlib JSON + optional PyYAML
for `.yaml`/`.yml` rulebooks).

Supported composable rule primitives (`check_type`):
1. `sql_assertion`         -- Read-only deterministic SQL SELECT assertion
                              (100% deterministic math, zero LLM arithmetic).
2. `duplicate_detector`    -- Exact & near-duplicate detector across any table
                              using normalized vendor (or `_entity_clusters`),
                              amount tolerance, date window, and fuzzy
                              invoice/description matching.
3. `s1_semantic_filter`    -- Fast SQL candidate pre-filter + System1Client
                              (`gemini_decision_2` default or `laya` offline)
                              `noul_batch` / `classify_batch` with 3-bucket
                              calibrated triage:
                                * HIGH_CONFIDENCE (prob >= high_threshold, default 0.85)
                                * NEEDS_REVIEW    (review_threshold <= prob < high_threshold, default 0.35-0.85)
                                * CLEAN           (prob < review_threshold)
4. `cross_table_deadline`  -- Cross-table date lag/deadline checks between
                              joined event and claim/notice tables.

Every contract/policy citation is dynamically verified against `documents.sqlite`
(TreeMemory or generic pages DB) or `documents_pages.json` / `contract_pages.json`
so zero hallucinated page citations can silently slip into a Proof Packet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import string
import time
from typing import Any, Sequence

from ._util import (
    DEFAULT_SQLITE_QUERY_TIMEOUT_S,
    open_readonly_sqlite,
    parse_common_date,
    parse_env_file,
    set_query_deadline,
    set_readonly_authorizer,
)
from .system1 import System1Backend, System1Client

try:
    import yaml as _pyyaml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency
    _pyyaml = None


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

# Non-invoice grouping identifiers that legitimately repeat across recurring payments
# and must NEVER be passed as `invoice_col` to `duplicate_detector`.
_NON_INVOICE_GROUPING_COLS: frozenset[str] = frozenset({
    "contract_number",
    "contract_no",
    "contract_id",
    "project_id",
    "project_no",
    "project_number",
    "account_name",
    "account_no",
    "account_number",
    "account_id",
    "cost_code",
    "matter_id",
    "matter_no",
    "matter_number",
    "department",
    "department_name",
    "fund_code",
    "vendor_id",
    "supplier_id",
    "company_id",
    "pay_app_no",
    "fiscal_year",
})


def _extract_template_fields(template: str) -> list[str]:
    fields: list[str] = []
    try:
        for _, field_name, _, _ in string.Formatter().parse(template):
            if field_name:
                base = field_name.split(".")[0].split("[")[0].strip()
                if base and base not in fields:
                    fields.append(base)
    except Exception:
        pass
    return fields


def _probe_select_output_columns(conn: sqlite3.Connection, sql_clean: str) -> list[str] | None:
    """Safely inspect SELECT output column names without returning rows."""
    try:
        cur = conn.execute(f"SELECT * FROM ({sql_clean}) LIMIT 0")
        return [d[0] for d in (cur.description or [])]
    except Exception:
        return None


_INTERNAL_ID_COLS: frozenset[str] = frozenset({"_source_row", "rowid", "_rowid_", "oid"})
_BAD_RECORD_ID_EXPR_RE = re.compile(
    r"(?i)(?:\b(?:_source_row|rowid|_rowid_|oid)\s+AS\s+record_id\b|\|\|[^,]*\bAS\s+record_id\b)"
)
_CANDIDATE_SQL_LIMIT_RE = re.compile(r"(?i)\bLIMIT\s+\d+\b")


def _table_has_business_id_col(cols: set[str] | None) -> bool:
    if not cols:
        return True
    for c in cols:
        cl = c.lower()
        if cl.startswith("_"):
            continue
        if cl == "id" or cl.endswith(("_id", "_no", "_num", "_number", "_code", "_ref")):
            return True
    return False


BUCKET_HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
BUCKET_NEEDS_REVIEW = "NEEDS_REVIEW"
BUCKET_CLEAN = "CLEAN"

DEFAULT_SCHEMA_VERSION = "1.0"
VALID_SCHEMA_VERSIONS = ("1.0",)

DEFAULT_MAX_ROWS = 50_000
DEFAULT_S1_MAX_ITEMS = 5_000
DEFAULT_MIN_QUOTE_CHARS = 12

VALID_SEVERITIES = ("high", "medium", "low")
VALID_CHECK_TYPES = (
    "sql_assertion",
    "duplicate_detector",
    "s1_semantic_filter",
    "cross_table_deadline",
)

ALLOWED_RULEBOOK_KEYS = frozenset({
    "schema_version",
    "rulebook_id",
    "id",
    "domain",
    "title",
    "description",
    "contract_doc",
    "metadata",
    "rules",
})
ALLOWED_RULE_BASE_KEYS = frozenset({
    "rule_id",
    "id",
    "category",
    "title",
    "severity",
    "check_type",
    "contract_citation",
    "citation",
    "description",
    "enabled",
    "params",
})
ALLOWED_CITATION_KEYS = frozenset({
    "doc",
    "document",
    "pages",
    "page",
    "clause_ref",
    "clause",
    "verbatim_quote",
    "quote",
    "allow_short_quote",
})
ALLOWED_PARAMS_BY_CHECK_TYPE: dict[str, frozenset[str]] = {
    "sql_assertion": frozenset({
        "sql",
        "query",
        "sql_params",
        "source_table",
        "table",
        "count_sql",
        "formula_template",
        "summary_template",
        "max_rows",
        "truncate_on_max_rows",
        "query_timeout_s",
    }),
    "duplicate_detector": frozenset({
        "table",
        "id_col",
        "vendor_col",
        "amount_col",
        "date_col",
        "invoice_col",
        "description_col",
        "use_entity_clusters",
        "entity_cluster_table",
        "amount_tolerance_usd",
        "amount_tolerance_pct",
        "date_window_days",
        "fuzzy_threshold",
        "high_threshold",
        "min_amount_usd",
        "include_negative_amounts",
        "where_sql",
        "filters",
        "max_rows",
        "truncate_on_max_rows",
        "query_timeout_s",
    }),
    "s1_semantic_filter": frozenset({
        "candidate_sql",
        "sql",
        "table",
        "source_table",
        "count_sql",
        "where_sql",
        "filters",
        "id_col",
        "amount_col",
        "item_template",
        "text_cols",
        "batch_size",
        "high_threshold",
        "review_threshold",
        "s1_mode",
        "choices",
        "question",
        "s1_question",
        "statement",
        "s1_statement",
        "flag_choices",
        "positive_choices",
        "summary_template",
        "max_items",
        "max_rows",
        "truncate_on_max_rows",
        "query_timeout_s",
    }),
    "cross_table_deadline": frozenset({
        "left_table",
        "right_table",
        "left_join_col",
        "right_join_col",
        "left_date_col",
        "right_date_col",
        "max_days",
        "id_col",
        "exposure_col",
        "amount_col",
        "offset_col",
        "min_exposure_usd",
        "direction",
        "aggregate_right",
        "flag_missing_date",
        "left_where_sql",
        "right_where_sql",
        "left_filters",
        "right_filters",
        "max_rows",
        "truncate_on_max_rows",
        "query_timeout_s",
    }),
}

# Gemini Decision 2 default pricing estimate ($ per 1M input tokens; 0 output tokens).
DEFAULT_GEMINI_D2_COST_PER_1M_INPUT = 0.10


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractCitation:
    doc: str = ""
    pages: list[int] = field(default_factory=list)
    clause_ref: str = ""
    verbatim_quote: str = ""
    allow_short_quote: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None, default_doc: str = "") -> "ContractCitation":
        if not data:
            return cls(doc=default_doc)
        raw_pages = data.get("pages")
        if raw_pages is None and data.get("page") is not None:
            raw_pages = [data.get("page")]
        pages: list[int] = []
        if isinstance(raw_pages, (list, tuple)):
            for p in raw_pages:
                try:
                    pages.append(int(p))
                except (TypeError, ValueError):
                    pass
        elif isinstance(raw_pages, int):
            pages = [raw_pages]
        return cls(
            doc=str(data.get("doc") or data.get("document") or default_doc or "").strip(),
            pages=pages,
            clause_ref=str(data.get("clause_ref") or data.get("clause") or "").strip(),
            verbatim_quote=str(data.get("verbatim_quote") or data.get("quote") or "").strip(),
            allow_short_quote=bool(data.get("allow_short_quote", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "pages": list(self.pages),
            "clause_ref": self.clause_ref,
            "verbatim_quote": self.verbatim_quote,
            "allow_short_quote": self.allow_short_quote,
        }


@dataclass(frozen=True)
class VerifiedCitation:
    doc: str
    pages: list[int]
    clause_ref: str
    claimed_quote: str
    verified: bool
    verification_status: str
    verified_quote: str
    verified_pages: list[int] = field(default_factory=list)
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "pages": list(self.pages),
            "clause_ref": self.clause_ref,
            "claimed_quote": self.claimed_quote,
            "verified": self.verified,
            "verification_status": self.verification_status,
            "verified_quote": self.verified_quote,
            "verified_pages": list(self.verified_pages),
            "warning": self.warning,
        }


@dataclass
class AuditRule:
    rule_id: str
    category: str
    title: str
    severity: str
    check_type: str
    contract_citation: ContractCitation
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_doc: str = "") -> "AuditRule":
        rule_id = str(data.get("rule_id") or data.get("id") or "").strip()
        if not rule_id:
            raise ValueError("Each audit rule must specify a non-empty 'rule_id'.")
        check_type = str(data.get("check_type") or "").strip().lower()
        if check_type not in VALID_CHECK_TYPES:
            raise ValueError(
                f"Rule {rule_id!r} has unsupported check_type={check_type!r}. "
                f"Expected one of {VALID_CHECK_TYPES}."
            )
        severity = str(data.get("severity") or "medium").strip().lower()
        if severity not in VALID_SEVERITIES:
            severity = "medium"
        citation = ContractCitation.from_dict(
            data.get("contract_citation") or data.get("citation"),
            default_doc=default_doc,
        )
        # Merge nested `params` with top-level rule-specific keys so both schemas work cleanly.
        reserved = {
            "rule_id",
            "id",
            "category",
            "title",
            "severity",
            "check_type",
            "contract_citation",
            "citation",
            "description",
            "enabled",
            "params",
        }
        merged_params: dict[str, Any] = {}
        for k, v in data.items():
            if k not in reserved:
                merged_params[k] = v
        if isinstance(data.get("params"), dict):
            merged_params.update(data["params"])

        return cls(
            rule_id=rule_id,
            category=str(data.get("category") or "general").strip(),
            title=str(data.get("title") or rule_id).strip(),
            severity=severity,
            check_type=check_type,
            contract_citation=citation,
            params=merged_params,
            description=str(data.get("description") or "").strip(),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class Rulebook:
    rulebook_id: str
    domain: str
    title: str
    description: str
    rules: list[AuditRule]
    contract_doc: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = DEFAULT_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rulebook":
        schema_version = str(data.get("schema_version") or DEFAULT_SCHEMA_VERSION).strip()
        if schema_version not in VALID_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported rulebook schema_version={schema_version!r}. "
                f"Expected one of {VALID_SCHEMA_VERSIONS}."
            )
        rulebook_id = str(data.get("rulebook_id") or data.get("id") or "rulebook").strip()
        domain = str(data.get("domain") or "general").strip()
        title = str(data.get("title") or rulebook_id).strip()
        description = str(data.get("description") or "").strip()
        contract_doc = data.get("contract_doc")
        default_doc = str(contract_doc).strip() if contract_doc else ""
        raw_rules = data.get("rules")
        if not isinstance(raw_rules, list):
            raise ValueError("Rulebook must contain a 'rules' list.")
        rules = [AuditRule.from_dict(r, default_doc=default_doc) for r in raw_rules]
        meta = dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {}
        return cls(
            rulebook_id=rulebook_id,
            domain=domain,
            title=title,
            description=description,
            rules=rules,
            contract_doc=default_doc or None,
            metadata=meta,
            schema_version=schema_version,
        )


@dataclass
class AuditFinding:
    finding_id: str
    rule_id: str
    rule_title: str
    category: str
    severity: str
    bucket: str
    record_id: str
    source_table: str
    source_file: str
    source_row: int | str | None
    overcharge_usd: float
    confidence: float
    formula: str
    summary: str
    citation: VerifiedCitation
    raw_record: dict[str, Any]
    s1_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "rule_id": self.rule_id,
            "rule_title": self.rule_title,
            "category": self.category,
            "severity": self.severity,
            "bucket": self.bucket,
            "record_id": self.record_id,
            "source_table": self.source_table,
            "source_file": self.source_file,
            "source_row": self.source_row,
            "overcharge_usd": round(float(self.overcharge_usd), 2),
            "confidence": round(float(self.confidence), 4),
            "formula": self.formula,
            "summary": self.summary,
            "citation": self.citation.to_dict(),
            "raw_record": self.raw_record,
            "s1_receipt": self.s1_receipt,
        }


@dataclass
class RuleRunSummary:
    rule_id: str
    title: str
    category: str
    severity: str
    check_type: str
    rows_scanned: int
    high_confidence_count: int
    needs_review_count: int
    clean_count: int
    high_confidence_exposure_usd: float
    needs_review_exposure_usd: float
    citation_verified: bool
    citation_status: str
    citation_warning: str | None
    runtime_ms: float
    s1_items_scored: int = 0
    s1_input_tokens: int = 0
    s1_cost_usd: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "title": self.title,
            "category": self.category,
            "severity": self.severity,
            "check_type": self.check_type,
            "rows_scanned": self.rows_scanned,
            "high_confidence_count": self.high_confidence_count,
            "needs_review_count": self.needs_review_count,
            "clean_count": self.clean_count,
            "high_confidence_exposure_usd": round(self.high_confidence_exposure_usd, 2),
            "needs_review_exposure_usd": round(self.needs_review_exposure_usd, 2),
            "citation_verified": self.citation_verified,
            "citation_status": self.citation_status,
            "citation_warning": self.citation_warning,
            "runtime_ms": round(self.runtime_ms, 2),
            "s1_items_scored": self.s1_items_scored,
            "s1_input_tokens": self.s1_input_tokens,
            "s1_cost_usd": round(self.s1_cost_usd, 6),
            "error": self.error,
        }


@dataclass
class AuditReport:
    audit_id: str
    rulebook_id: str
    domain: str
    title: str
    description: str
    ledger_db: str
    docs_path: str | None
    s1_backend: str
    started_at: str
    runtime_ms: float
    records_scanned: int
    total_high_confidence_exposure_usd: float
    total_needs_review_exposure_usd: float
    total_flagged_exposure_usd: float
    high_confidence_count: int
    needs_review_count: int
    clean_count: int
    unverified_citations_count: int
    s1_calls: int
    s1_items_scored: int
    s1_input_tokens: int
    s1_estimated_cost_usd: float
    receipt_sha256: str
    rule_summaries: list[RuleRunSummary] = field(default_factory=list)
    findings: list[AuditFinding] = field(default_factory=list)
    failed_rules_count: int = 0
    verified_citations_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "rulebook_id": self.rulebook_id,
            "domain": self.domain,
            "title": self.title,
            "description": self.description,
            "ledger_db": self.ledger_db,
            "docs_path": self.docs_path,
            "s1_backend": self.s1_backend,
            "started_at": self.started_at,
            "runtime_ms": round(self.runtime_ms, 2),
            "records_scanned": self.records_scanned,
            "total_high_confidence_exposure_usd": round(self.total_high_confidence_exposure_usd, 2),
            "total_needs_review_exposure_usd": round(self.total_needs_review_exposure_usd, 2),
            "total_flagged_exposure_usd": round(self.total_flagged_exposure_usd, 2),
            "high_confidence_count": self.high_confidence_count,
            "needs_review_count": self.needs_review_count,
            "clean_count": self.clean_count,
            "verified_citations_count": self.verified_citations_count,
            "unverified_citations_count": self.unverified_citations_count,
            "failed_rules_count": self.failed_rules_count,
            "s1_calls": self.s1_calls,
            "s1_items_scored": self.s1_items_scored,
            "s1_input_tokens": self.s1_input_tokens,
            "s1_estimated_cost_usd": round(self.s1_estimated_cost_usd, 6),
            "receipt_sha256": self.receipt_sha256,
            "rule_summaries": [r.to_dict() for r in self.rule_summaries],
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# JSON / Optional PyYAML Rulebook Loader & Schema Validator
# ---------------------------------------------------------------------------


def parse_rulebook_text(text: str, suffix: str = ".json") -> dict[str, Any]:
    """Parse rulebook JSON (stdlib) or YAML (requires PyYAML `yaml.safe_load`)."""
    suf = (suffix or "").lower()
    stripped = text.lstrip()
    if suf == ".json" or stripped.startswith("{"):
        data = json.loads(text)
    elif suf in (".yaml", ".yml") or suf == "":
        if _pyyaml is None:
            raise RuntimeError(
                "PyYAML is required to load .yaml/.yml rulebooks (`pip install pyyaml`), "
                "or convert your rulebook to .json (zero dependencies)."
            )
        data = _pyyaml.safe_load(text)
    else:
        raise ValueError(f"Unsupported rulebook file format {suffix!r}; expected .json, .yaml, or .yml.")
    if not isinstance(data, dict):
        raise ValueError(f"Rulebook root must be an object/mapping, got {type(data).__name__}.")
    return data


def load_rulebook(source: str | Path | dict[str, Any] | Rulebook) -> Rulebook:
    """Load a declarative Rulebook from a `.json`/`.yaml`/`.yml` path, dict, or Rulebook."""
    if isinstance(source, Rulebook):
        return source
    if isinstance(source, dict):
        return Rulebook.from_dict(source)
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Rulebook file not found: {p}")
    text = p.read_text(encoding="utf-8")
    data = parse_rulebook_text(text, suffix=p.suffix)
    return Rulebook.from_dict(data)


def validate_rulebook(
    rulebook: str | Path | dict[str, Any] | Rulebook,
    ledger_db: str | Path | None = None,
) -> list[str]:
    """Validate rulebook schema, keys, check types, SQL safety, and optional ledger tables/columns.

    Returns a list of human-readable error strings (empty list means valid).
    """
    errors: list[str] = []
    raw_dict: dict[str, Any] | None = None

    if isinstance(rulebook, Rulebook):
        raw_dict = {
            "schema_version": rulebook.schema_version,
            "rulebook_id": rulebook.rulebook_id,
            "domain": rulebook.domain,
            "title": rulebook.title,
            "description": rulebook.description,
            "contract_doc": rulebook.contract_doc,
            "metadata": rulebook.metadata,
            "rules": [
                {
                    "rule_id": r.rule_id,
                    "category": r.category,
                    "title": r.title,
                    "severity": r.severity,
                    "check_type": r.check_type,
                    "contract_citation": r.contract_citation.to_dict(),
                    "description": r.description,
                    "enabled": r.enabled,
                    "params": dict(r.params),
                }
                for r in rulebook.rules
            ],
        }
    elif isinstance(rulebook, dict):
        raw_dict = rulebook
    else:
        p = Path(rulebook)
        if not p.exists():
            return [f"Rulebook file not found: {p}"]
        try:
            raw_dict = parse_rulebook_text(p.read_text(encoding="utf-8"), suffix=p.suffix)
        except Exception as exc:
            return [f"Failed to parse rulebook {p}: {exc}"]

    # 1. Top-level schema checks
    unknown_top = sorted(set(raw_dict.keys()) - ALLOWED_RULEBOOK_KEYS)
    if unknown_top:
        errors.append(f"Unknown top-level rulebook key(s): {unknown_top}")

    sv = str(raw_dict.get("schema_version") or DEFAULT_SCHEMA_VERSION).strip()
    if sv not in VALID_SCHEMA_VERSIONS:
        errors.append(f"Unsupported schema_version={sv!r}; expected one of {VALID_SCHEMA_VERSIONS}.")

    raw_rules = raw_dict.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        errors.append("Rulebook must contain a non-empty 'rules' list.")
        return errors

    conn: sqlite3.Connection | None = None
    table_cols_cache: dict[str, set[str]] = {}
    if ledger_db is not None:
        lp = Path(ledger_db)
        if not lp.exists():
            errors.append(f"Ledger SQLite database not found: {lp}")
        else:
            try:
                conn = open_readonly_sqlite(lp)
            except Exception as exc:
                errors.append(f"Failed to open ledger database {lp}: {exc}")

    def _check_table(tbl: str, ctx: str) -> set[str] | None:
        if conn is None:
            return None
        if tbl in table_cols_cache:
            return table_cols_cache[tbl]
        try:
            cols = set(_get_table_columns(conn, tbl))
            table_cols_cache[tbl] = cols
            return cols
        except Exception as exc:
            errors.append(f"{ctx}: {exc}")
            return None

    try:
        seen_ids: set[str] = set()
        for idx, rdata in enumerate(raw_rules):
            if not isinstance(rdata, dict):
                errors.append(f"rules[{idx}] must be an object/mapping.")
                continue
            rid = str(rdata.get("rule_id") or rdata.get("id") or "").strip()
            ctx = f"rule {rid!r}" if rid else f"rules[{idx}]"
            if not rid:
                errors.append(f"rules[{idx}]: missing non-empty 'rule_id'.")
            elif rid in seen_ids:
                errors.append(f"{ctx}: duplicate rule_id.")
            else:
                seen_ids.add(rid)

            ctype = str(rdata.get("check_type") or "").strip().lower()
            if ctype not in VALID_CHECK_TYPES:
                errors.append(f"{ctx}: unsupported check_type={ctype!r}; expected one of {VALID_CHECK_TYPES}.")
                continue

            sev = rdata.get("severity")
            if sev is not None and str(sev).strip().lower() not in VALID_SEVERITIES:
                errors.append(f"{ctx}: invalid severity={sev!r}; expected one of {VALID_SEVERITIES}.")

            cit_raw = rdata.get("contract_citation") or rdata.get("citation")
            if cit_raw is not None:
                if not isinstance(cit_raw, dict):
                    errors.append(f"{ctx}: contract_citation must be an object/mapping.")
                else:
                    bad_cit_keys = sorted(set(cit_raw.keys()) - ALLOWED_CITATION_KEYS)
                    if bad_cit_keys:
                        errors.append(f"{ctx}: unknown contract_citation key(s): {bad_cit_keys}")

            allowed_p = ALLOWED_PARAMS_BY_CHECK_TYPE[ctype]
            nested_params = rdata.get("params")
            if nested_params is not None and not isinstance(nested_params, dict):
                errors.append(f"{ctx}: 'params' must be an object/mapping.")
                continue

            merged: dict[str, Any] = {}
            unknown_rule_keys: list[str] = []
            for k, v in rdata.items():
                if k in ALLOWED_RULE_BASE_KEYS:
                    continue
                if k in allowed_p:
                    merged[k] = v
                else:
                    unknown_rule_keys.append(k)
            if isinstance(nested_params, dict):
                for k, v in nested_params.items():
                    if k not in allowed_p:
                        unknown_rule_keys.append(f"params.{k}")
                    else:
                        merged[k] = v
            if unknown_rule_keys:
                errors.append(f"{ctx}: unknown key(s) for {ctype}: {sorted(set(unknown_rule_keys))}")

            # Validate check-specific required parameters, SQL safety, and optional DB schema
            if ctype == "sql_assertion":
                sql_raw = str(merged.get("sql") or merged.get("query") or "").strip()
                if not sql_raw:
                    errors.append(f"{ctx}: sql_assertion requires non-empty 'sql'.")
                else:
                    try:
                        sql_clean = _validate_readonly_select(sql_raw)
                        src_tbl_for_id = str(merged.get("source_table") or merged.get("table") or "").strip()
                        src_cols_for_id: set[str] | None = None
                        if conn is not None and src_tbl_for_id:
                            try:
                                src_cols_for_id = set(_get_table_columns(conn, src_tbl_for_id))
                            except Exception:
                                src_cols_for_id = None
                        if _BAD_RECORD_ID_EXPR_RE.search(sql_clean) and _table_has_business_id_col(src_cols_for_id):
                            errors.append(
                                f"{ctx}: sql_assertion must NOT alias internal row metadata (_source_row/rowid) or "
                                "concatenated expressions (||) as 'record_id'. Select the table's natural business ID column AS record_id."
                            )
                        if conn is not None and not merged.get("sql_params"):
                            try:
                                conn.execute(f"EXPLAIN QUERY PLAN {sql_clean}").fetchall()
                                out_cols = _probe_select_output_columns(conn, sql_clean)
                                if out_cols is not None:
                                    id_col_hint = str(merged.get("id_col") or "").strip()
                                    if (
                                        "record_id" not in out_cols
                                        and "id" not in out_cols
                                        and (not id_col_hint or id_col_hint not in out_cols)
                                    ):
                                        errors.append(
                                            f"{ctx}: sql_assertion must return a 'record_id' (or 'id') column "
                                            f"(got columns: {out_cols}). Alias your primary key column as 'record_id'."
                                        )
                            except Exception as exc:
                                errors.append(f"{ctx}: SQL verification failed against ledger: {exc}")
                    except Exception as exc:
                        errors.append(f"{ctx}: invalid SQL: {exc}")
                src_tbl = str(merged.get("source_table") or merged.get("table") or "").strip()
                if src_tbl:
                    _check_table(src_tbl, ctx)
                if merged.get("count_sql"):
                    try:
                        csql = _validate_readonly_select(str(merged["count_sql"]))
                        if conn is not None:
                            conn.execute(f"EXPLAIN QUERY PLAN {csql}").fetchall()
                    except Exception as exc:
                        errors.append(f"{ctx}: invalid count_sql: {exc}")

            elif ctype == "duplicate_detector":
                tbl = str(merged.get("table") or "").strip()
                if not tbl:
                    errors.append(f"{ctx}: duplicate_detector requires 'table'.")
                else:
                    cols = _check_table(tbl, ctx)
                    if cols is not None:
                        for ckey in ("id_col", "vendor_col", "amount_col", "date_col", "invoice_col", "description_col"):
                            cval = merged.get(ckey)
                            if cval and str(cval) not in cols:
                                errors.append(f"{ctx}: {ckey}={cval!r} not found in table {tbl!r}.")
                        inv_col = str(merged.get("invoice_col") or "").strip()
                        if inv_col and inv_col.lower() in _NON_INVOICE_GROUPING_COLS:
                            errors.append(
                                f"{ctx}: duplicate_detector invoice_col={inv_col!r} is a recurring grouping key "
                                f"(not a unique invoice/voucher number). Set invoice_col to a true invoice/voucher column or null."
                            )
                        dup_id_col = str(merged.get("id_col") or "").strip()
                        if dup_id_col.lower() in _INTERNAL_ID_COLS and _table_has_business_id_col(cols):
                            errors.append(
                                f"{ctx}: duplicate_detector id_col={dup_id_col!r} is internal row metadata; "
                                f"use the table's natural business ID column instead."
                            )
                        if merged.get("filters") is not None:
                            try:
                                _build_structured_filters(merged.get("filters"), cols)
                            except Exception as exc:
                                errors.append(f"{ctx}: invalid filters: {exc}")
                if merged.get("where_sql"):
                    try:
                        _validate_where_fragment(str(merged["where_sql"]))
                    except Exception as exc:
                        errors.append(f"{ctx}: invalid where_sql: {exc}")

            elif ctype == "s1_semantic_filter":
                cand_sql = merged.get("candidate_sql") or merged.get("sql")
                tbl = str(merged.get("table") or merged.get("source_table") or "").strip()
                if not cand_sql and not tbl:
                    errors.append(f"{ctx}: s1_semantic_filter requires 'candidate_sql' or 'table'.")
                if cand_sql:
                    try:
                        csql_clean = _validate_readonly_select(str(cand_sql))
                        if _CANDIDATE_SQL_LIMIT_RE.search(csql_clean):
                            errors.append(
                                f"{ctx}: s1_semantic_filter candidate_sql must NOT use arbitrary LIMIT N truncation "
                                "(which silently drops rows beyond row N). Narrow candidates via WHERE predicates and an ID-free item_template."
                            )
                        if conn is not None:
                            try:
                                conn.execute(f"EXPLAIN QUERY PLAN {csql_clean}").fetchall()
                                c_out_cols = _probe_select_output_columns(conn, csql_clean)
                                if c_out_cols is not None:
                                    c_out_set = set(c_out_cols)
                                    for ckey in ("id_col", "amount_col"):
                                        cval = merged.get(ckey)
                                        if cval and str(cval) not in c_out_set:
                                            errors.append(
                                                f"{ctx}: candidate_sql must return {ckey}={cval!r} (got columns: {c_out_cols})."
                                            )
                                    itpl = merged.get("item_template")
                                    if itpl:
                                        missing_tpl = [
                                            f for f in _extract_template_fields(str(itpl)) if f not in c_out_set
                                        ]
                                        if missing_tpl:
                                            errors.append(
                                                f"{ctx}: candidate_sql omits column(s) {missing_tpl} referenced by item_template "
                                                f"(got columns: {c_out_cols})."
                                            )
                            except Exception as exc:
                                errors.append(f"{ctx}: candidate_sql verification failed against ledger: {exc}")
                    except Exception as exc:
                        errors.append(f"{ctx}: invalid candidate_sql: {exc}")
                if tbl:
                    cols = _check_table(tbl, ctx)
                    if cols is not None:
                        s1_id_col = str(merged.get("id_col") or "").strip()
                        if s1_id_col.lower() in _INTERNAL_ID_COLS and _table_has_business_id_col(cols):
                            errors.append(
                                f"{ctx}: s1_semantic_filter id_col={s1_id_col!r} is internal row metadata; "
                                f"use the table's natural business ID column instead."
                            )
                        for ckey in ("id_col", "amount_col"):
                            cval = merged.get(ckey)
                            if cval and not cand_sql and str(cval) not in cols:
                                errors.append(f"{ctx}: {ckey}={cval!r} not found in table {tbl!r}.")
                        if isinstance(merged.get("text_cols"), list) and not cand_sql:
                            for tc in merged["text_cols"]:
                                if str(tc) not in cols:
                                    errors.append(f"{ctx}: text_col {tc!r} not found in table {tbl!r}.")
                        if merged.get("filters") is not None:
                            try:
                                _build_structured_filters(merged.get("filters"), cols)
                            except Exception as exc:
                                errors.append(f"{ctx}: invalid filters: {exc}")
                if merged.get("where_sql"):
                    try:
                        _validate_where_fragment(str(merged["where_sql"]))
                    except Exception as exc:
                        errors.append(f"{ctx}: invalid where_sql: {exc}")
                s1_mode = str(merged.get("s1_mode") or ("choice" if merged.get("choices") else "noul")).strip().lower()
                if s1_mode not in ("noul", "choice"):
                    errors.append(f"{ctx}: unsupported s1_mode={s1_mode!r}; expected 'noul' or 'choice'.")
                if s1_mode == "choice":
                    if not merged.get("choices"):
                        errors.append(f"{ctx}: choice mode requires non-empty 'choices'.")
                    fc = merged.get("flag_choices") or merged.get("positive_choices") or []
                    if not isinstance(fc, (list, tuple, set)) or not [x for x in fc if str(x).strip()]:
                        errors.append(f"{ctx}: choice mode requires non-empty 'flag_choices'.")

            elif ctype == "cross_table_deadline":
                req_keys = (
                    "left_table",
                    "right_table",
                    "left_join_col",
                    "right_join_col",
                    "left_date_col",
                    "right_date_col",
                )
                missing = [k for k in req_keys if not str(merged.get(k) or "").strip()]
                if missing:
                    errors.append(f"{ctx}: cross_table_deadline missing required key(s): {missing}")
                else:
                    ltbl = str(merged["left_table"]).strip()
                    rtbl = str(merged["right_table"]).strip()
                    lcols = _check_table(ltbl, ctx)
                    rcols = _check_table(rtbl, ctx)
                    if lcols is not None:
                        for ck in ("left_join_col", "left_date_col", "id_col", "exposure_col", "amount_col", "offset_col"):
                            cv = merged.get(ck)
                            if cv and str(cv) not in lcols:
                                errors.append(f"{ctx}: {ck}={cv!r} not found in left_table {ltbl!r}.")
                        if merged.get("left_filters") is not None:
                            try:
                                _build_structured_filters(merged.get("left_filters"), lcols)
                            except Exception as exc:
                                errors.append(f"{ctx}: invalid left_filters: {exc}")
                    if rcols is not None:
                        for ck in ("right_join_col", "right_date_col"):
                            cv = merged.get(ck)
                            if cv and str(cv) not in rcols:
                                errors.append(f"{ctx}: {ck}={cv!r} not found in right_table {rtbl!r}.")
                        if merged.get("right_filters") is not None:
                            try:
                                _build_structured_filters(merged.get("right_filters"), rcols)
                            except Exception as exc:
                                errors.append(f"{ctx}: invalid right_filters: {exc}")
                for wk in ("left_where_sql", "right_where_sql"):
                    if merged.get(wk):
                        try:
                            _validate_where_fragment(str(merged[wk]))
                        except Exception as exc:
                            errors.append(f"{ctx}: invalid {wk}: {exc}")
    finally:
        if conn is not None:
            conn.close()

    return errors


# ---------------------------------------------------------------------------
# Document Corpus & Anti-Hallucination Citation Verification
# ---------------------------------------------------------------------------


def _normalize_match_text(text: str) -> str:
    """Normalize typography & whitespace for exact quote verification (no fuzzy fabrication)."""
    s = (text or "").replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u00ad", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_verbatim_snippet(page_text: str, needle: str, context_chars: int = 160) -> str:
    """Extract exact verbatim text from the indexed PDF page around `needle`."""
    norm_page = _normalize_match_text(page_text)
    norm_needle = _normalize_match_text(needle)
    if not norm_page:
        return ""
    if not norm_needle:
        return norm_page[:420] + ("..." if len(norm_page) > 420 else "")
    idx = norm_page.lower().find(norm_needle.lower())
    if idx < 0:
        # Try first segment if ellipsis-separated
        segs = [seg.strip() for seg in re.split(r"\.\.\.|…", norm_needle) if seg.strip()]
        if segs:
            idx = norm_page.lower().find(segs[0].lower())
            if idx >= 0:
                end_idx = idx + len(segs[0])
                if len(segs) > 1:
                    last_pos = norm_page.lower().find(segs[-1].lower(), end_idx)
                    if last_pos >= 0:
                        end_idx = last_pos + len(segs[-1])
                start = max(0, idx - context_chars)
                stop = min(len(norm_page), end_idx + context_chars)
                prefix = "..." if start > 0 else ""
                suffix = "..." if stop < len(norm_page) else ""
                return f"{prefix}{norm_page[start:stop].strip()}{suffix}"
        return norm_page[:420] + ("..." if len(norm_page) > 420 else "")
    start = max(0, idx - context_chars)
    stop = min(len(norm_page), idx + len(norm_needle) + context_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if stop < len(norm_page) else ""
    return f"{prefix}{norm_page[start:stop].strip()}{suffix}"


def _quote_matches_text(quote: str, text: str) -> bool:
    """Verify every non-empty ellipsis-separated segment of `quote` exists in order in `text`
    with word/numeric boundary enforcement (e.g. '1.3' does NOT match '11.3' or '$1.35')."""
    norm_q = _normalize_match_text(quote).lower()
    norm_t = _normalize_match_text(text).lower()
    if not norm_q or not norm_t:
        return False
    segments = [seg.strip() for seg in re.split(r"\.\.\.|…", norm_q) if seg.strip()]
    if not segments:
        return False
    cursor = 0
    for seg in segments:
        escaped = re.escape(seg)
        if seg[0].isdigit():
            prefix = r"(?<![a-z0-9$])"
        elif seg[0].isalnum():
            prefix = r"(?<![a-z0-9])"
        else:
            prefix = ""
        suffix = r"(?![a-z0-9])" if seg[-1].isalnum() else ""
        m = re.search(prefix + escaped + suffix, norm_t[cursor:])
        if not m:
            return False
        cursor += m.end()
    return True


class DocumentCorpus:
    """Read-only page index supporting `documents.sqlite`, `TreeMemory`, and `*_pages.json`."""

    def __init__(self) -> None:
        # doc_key -> {page_number: text}
        self._docs: dict[str, dict[int, str]] = {}
        # alias (lowercased) -> canonical doc_key
        self._aliases: dict[str, str] = {}
        self._doc_titles: dict[str, str] = {}

    @property
    def is_loaded(self) -> bool:
        return bool(self._docs)

    def _register_doc(self, doc_key: str, aliases: Sequence[str] = (), title: str | None = None) -> None:
        self._docs.setdefault(doc_key, {})
        if title:
            self._doc_titles[doc_key] = title
        candidates = [doc_key, Path(doc_key).name, Path(doc_key).stem]
        if title:
            candidates.extend([title, Path(title).name, Path(title).stem])
        for a in aliases:
            if a:
                candidates.extend([a, Path(a).name, Path(a).stem])
        for c in candidates:
            norm = c.strip().lower()
            if norm:
                self._aliases.setdefault(norm, doc_key)

    def _add_page(self, doc_key: str, page_number: int, text: str, aliases: Sequence[str] = (), title: str | None = None) -> None:
        self._register_doc(doc_key, aliases=aliases, title=title)
        self._docs[doc_key][int(page_number)] = str(text or "")

    @classmethod
    def load(cls, docs_path: str | Path | None) -> "DocumentCorpus":
        corpus = cls()
        if not docs_path:
            return corpus
        p = Path(docs_path)
        if not p.exists():
            raise FileNotFoundError(f"Document corpus path not found: {p}")

        if p.is_dir():
            # Load SQLite DBs first, then any pages JSON files in the directory.
            for db_name in ("documents.sqlite", "docs.sqlite", "tree_memory.sqlite"):
                candidate = p / db_name
                if candidate.exists():
                    corpus._load_sqlite(candidate)
            for jf in sorted(p.glob("*pages*.json")):
                corpus._load_json(jf)
            return corpus

        if p.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
            corpus._load_sqlite(p)
        elif p.suffix.lower() == ".json":
            corpus._load_json(p)
        else:
            # Sniff SQLite header vs JSON
            head = p.read_bytes()[:16]
            if head.startswith(b"SQLite format 3"):
                corpus._load_sqlite(p)
            else:
                corpus._load_json(p)
        return corpus

    def _load_sqlite(self, db_path: Path) -> None:
        conn = _open_readonly_sqlite(db_path)
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            # 1. TreeMemory schema: contract_docs + contract_pages
            if "contract_pages" in tables:
                doc_meta: dict[str, tuple[str, str]] = {}
                if "contract_docs" in tables:
                    for row in conn.execute("SELECT doc_id, title, source_path FROM contract_docs"):
                        doc_meta[str(row["doc_id"])] = (
                            str(row["title"] or ""),
                            str(row["source_path"] or ""),
                        )
                for row in conn.execute("SELECT doc_id, page_number, text FROM contract_pages"):
                    did = str(row["doc_id"])
                    title, src = doc_meta.get(did, ("", ""))
                    self._add_page(
                        did,
                        int(row["page_number"]),
                        str(row["text"] or ""),
                        aliases=[title, src],
                        title=title or did,
                    )
                return

            # 2. Generic documents.sqlite schema (e.g. from ingest.py: document_pages / pdf_pages / pages)
            doc_lookup: dict[str, tuple[str, str]] = {}
            for doc_tbl in ("documents", "docs", "files"):
                if doc_tbl in tables:
                    cols = set(_get_table_columns(conn, doc_tbl))
                    id_col = _pick_col(cols, ("doc_id", "id", "document_id"))
                    name_col = _pick_col(cols, ("filename", "doc_name", "title", "source_file", "path", "name"))
                    path_col = _pick_col(cols, ("source_path", "path", "file_path", "source_file"))
                    if id_col and name_col:
                        sel = [f"{_qident(id_col)} AS _id", f"{_qident(name_col)} AS _name"]
                        if path_col:
                            sel.append(f"{_qident(path_col)} AS _path")
                        for r in conn.execute(f"SELECT {', '.join(sel)} FROM {_qident(doc_tbl)}"):
                            doc_lookup[str(r["_id"])] = (
                                str(r["_name"] or ""),
                                str(r["_path"] if path_col else ""),
                            )

            preferred_page_tables = ("document_pages", "pdf_pages", "pages", "doc_pages")
            ordered_tables = [t for t in preferred_page_tables if t in tables] + [
                t for t in sorted(tables) if t not in preferred_page_tables and not t.startswith("sqlite_") and not t.endswith("_fts")
            ]
            for tbl in ordered_tables:
                cols = set(_get_table_columns(conn, tbl))
                pcol = _pick_col(cols, ("page_number", "page_num", "page", "page_no"))
                tcol = _pick_col(cols, ("text", "content", "page_text", "body"))
                if not pcol or not tcol:
                    continue
                dcol = _pick_col(cols, ("doc_id", "document_id", "doc_name", "filename", "source_file", "document", "doc"))
                sel = [f"{_qident(pcol)} AS _p", f"{_qident(tcol)} AS _t"]
                if dcol:
                    sel.append(f"{_qident(dcol)} AS _d")
                loaded_any = False
                for r in conn.execute(f"SELECT {', '.join(sel)} FROM {_qident(tbl)}"):
                    raw_doc = str(r["_d"]) if dcol and r["_d"] is not None else db_path.stem
                    dname, dpath = doc_lookup.get(raw_doc, ("", ""))
                    canonical = dname or raw_doc
                    self._add_page(
                        canonical,
                        int(r["_p"]),
                        str(r["_t"] or ""),
                        aliases=[raw_doc, dname, dpath],
                        title=dname or raw_doc,
                    )
                    loaded_any = True
                if loaded_any:
                    return
        finally:
            conn.close()

    def _load_json(self, json_path: Path) -> None:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        default_doc = json_path.stem

        if isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                if not isinstance(item, dict):
                    continue
                dkey = str(
                    item.get("doc_id")
                    or item.get("doc")
                    or item.get("filename")
                    or item.get("source_file")
                    or default_doc
                )
                pnum = int(item.get("page_number") or item.get("page") or idx)
                self._add_page(dkey, pnum, str(item.get("text") or item.get("content") or ""))
            return

        if isinstance(data, dict):
            # Format A: Multi-document {"documents": [{"doc_id": ..., "pages": [...]}], ...}
            # Checked before "pages" because ingest.py emits both "documents" and flat "pages".
            if isinstance(data.get("documents"), list) and data["documents"]:
                for doc_obj in data["documents"]:
                    if not isinstance(doc_obj, dict):
                        continue
                    dkey = str(
                        doc_obj.get("source_file")
                        or doc_obj.get("filename")
                        or doc_obj.get("title")
                        or doc_obj.get("doc_id")
                        or default_doc
                    )
                    aliases = [
                        str(doc_obj.get(k) or "")
                        for k in ("doc_id", "filename", "title", "source_file", "source_path")
                    ]
                    for idx, pg in enumerate(doc_obj.get("pages") or [], start=1):
                        if not isinstance(pg, dict):
                            continue
                        pnum = int(pg.get("page_number") or pg.get("page") or idx)
                        self._add_page(
                            dkey,
                            pnum,
                            str(pg.get("text") or pg.get("content") or ""),
                            aliases=aliases,
                            title=str(doc_obj.get("title") or dkey),
                        )
                return

            # Format B: Single-doc {"document_title": ..., "pages": [...]} or flat multi-doc pages
            if isinstance(data.get("pages"), list):
                has_per_page_doc = any(
                    isinstance(pg, dict) and (pg.get("source_file") or pg.get("doc_id") or pg.get("filename"))
                    for pg in data["pages"]
                )
                if has_per_page_doc:
                    for idx, pg in enumerate(data["pages"], start=1):
                        if not isinstance(pg, dict):
                            continue
                        dkey = str(
                            pg.get("source_file")
                            or pg.get("filename")
                            or pg.get("doc_id")
                            or pg.get("doc")
                            or default_doc
                        )
                        aliases = [str(pg.get(k) or "") for k in ("doc_id", "source_file", "filename", "title")]
                        pnum = int(pg.get("page_number") or pg.get("page") or idx)
                        self._add_page(dkey, pnum, str(pg.get("text") or pg.get("content") or ""), aliases=aliases)
                    return

                title = str(
                    data.get("document_title")
                    or data.get("filename")
                    or data.get("doc_id")
                    or data.get("title")
                    or default_doc
                )
                aliases = [
                    str(data.get(k) or "")
                    for k in ("doc_id", "filename", "source_file", "source_path", "document_title", "title")
                ] + [json_path.name, json_path.stem]
                for idx, pg in enumerate(data["pages"], start=1):
                    if not isinstance(pg, dict):
                        continue
                    pnum = int(pg.get("page_number") or pg.get("page") or idx)
                    self._add_page(title, pnum, str(pg.get("text") or pg.get("content") or ""), aliases=aliases, title=title)
                return

            # Format C: {"doc_a.pdf": [{"page_number": 1, "text": ...}], ...}
            for k, val in data.items():
                if isinstance(val, list):
                    for idx, pg in enumerate(val, start=1):
                        if isinstance(pg, dict):
                            pnum = int(pg.get("page_number") or pg.get("page") or idx)
                            self._add_page(str(k), pnum, str(pg.get("text") or pg.get("content") or ""))
                        elif isinstance(pg, str):
                            self._add_page(str(k), idx, pg)

    def resolve_doc(self, requested_doc: str | None) -> str | None:
        if not self._docs:
            return None
        req = (requested_doc or "").strip()
        if not req:
            return next(iter(self._docs.keys())) if len(self._docs) == 1 else None
        low = req.lower()
        if low in self._aliases:
            return self._aliases[low]
        stem = Path(req).stem.lower()
        if stem in self._aliases:
            return self._aliases[stem]
        # Unique substring match fallback
        matches = [dk for dk in self._docs if low in dk.lower() or dk.lower() in low]
        if len(matches) == 1:
            return matches[0]
        return None

    def verify_citation(
        self,
        citation: ContractCitation,
        default_doc: str | None = None,
        *,
        min_quote_chars: int = DEFAULT_MIN_QUOTE_CHARS,
        allow_short_quote: bool = False,
    ) -> VerifiedCitation:
        """Dynamically verify a rule citation against indexed PDF pages.

        Guarantees zero hallucinated citations silently pass as verified.
        Requires a verbatim quote/clause match of at least `min_quote_chars`
        (unless `allow_short_quote=True`) for `verification_status="verified"`.
        Pages-only citations return `verification_status="page_only"` with `verified=False`.
        """
        doc_label = citation.doc or (default_doc or "")
        if not citation.pages and not citation.clause_ref and not citation.verbatim_quote:
            return VerifiedCitation(
                doc=doc_label,
                pages=[],
                clause_ref="",
                claimed_quote="",
                verified=False,
                verification_status="unverified_missing_citation",
                verified_quote="",
                verified_pages=[],
                warning="Rule defines no contract_citation pages or quote.",
            )

        if not self.is_loaded:
            return VerifiedCitation(
                doc=doc_label,
                pages=list(citation.pages),
                clause_ref=citation.clause_ref,
                claimed_quote=citation.verbatim_quote,
                verified=False,
                verification_status="unverified_no_docs",
                verified_quote=citation.verbatim_quote,
                verified_pages=[],
                warning="No indexed document corpus (`docs_path`) provided; citation could not be verified.",
            )

        resolved_doc = self.resolve_doc(doc_label)
        if not resolved_doc:
            return VerifiedCitation(
                doc=doc_label,
                pages=list(citation.pages),
                clause_ref=citation.clause_ref,
                claimed_quote=citation.verbatim_quote,
                verified=False,
                verification_status="doc_missing",
                verified_quote="",
                verified_pages=[],
                warning=(
                    f"UNVERIFIED CITATION: Document {doc_label!r} not found in corpus "
                    f"(available: {', '.join(sorted(self._docs.keys()))})."
                ),
            )

        pages_map = self._docs[resolved_doc]
        if not citation.pages:
            return VerifiedCitation(
                doc=resolved_doc,
                pages=[],
                clause_ref=citation.clause_ref,
                claimed_quote=citation.verbatim_quote,
                verified=False,
                verification_status="page_missing",
                verified_quote="",
                verified_pages=[],
                warning=f"UNVERIFIED CITATION: No 1-indexed page numbers specified for {resolved_doc!r}.",
            )

        missing_pages = [p for p in citation.pages if p not in pages_map]
        existing_pages = [p for p in citation.pages if p in pages_map]
        if missing_pages:
            max_p = max(pages_map.keys(), default=0)
            return VerifiedCitation(
                doc=resolved_doc,
                pages=list(citation.pages),
                clause_ref=citation.clause_ref,
                claimed_quote=citation.verbatim_quote,
                verified=False,
                verification_status="page_missing",
                verified_quote="",
                verified_pages=existing_pages,
                warning=(
                    f"UNVERIFIED CITATION: Cited page(s) {missing_pages} do not exist in "
                    f"{resolved_doc!r} (indexed pages: 1..{max_p})."
                ),
            )

        combined_cited_text = "\n".join(pages_map[p] for p in existing_pages)
        needle = citation.verbatim_quote or citation.clause_ref
        if needle:
            matched_pages = [p for p in existing_pages if _quote_matches_text(needle, pages_map[p])]
            matched_combined = bool(matched_pages) or _quote_matches_text(needle, combined_cited_text)
            if not matched_combined:
                # Helpful diagnostic: check if the quote actually lives on a different page
                other_pages = [
                    p
                    for p, txt in sorted(pages_map.items())
                    if p not in existing_pages and _quote_matches_text(needle, txt)
                ]
                hint = (
                    f" Matching text was found on page(s) {other_pages[:5]} instead."
                    if other_pages
                    else " No page in the document contains this verbatim text."
                )
                return VerifiedCitation(
                    doc=resolved_doc,
                    pages=list(citation.pages),
                    clause_ref=citation.clause_ref,
                    claimed_quote=citation.verbatim_quote,
                    verified=False,
                    verification_status="quote_mismatch",
                    verified_quote="",
                    verified_pages=[],
                    warning=(
                        f"UNVERIFIED CITATION: Claimed quote/clause not found on cited page(s) "
                        f"{existing_pages} of {resolved_doc!r}.{hint}"
                    ),
                )

            anchor_text = pages_map[matched_pages[0]] if matched_pages else combined_cited_text
            snippet = _extract_verbatim_snippet(anchor_text, needle)
            norm_needle = _normalize_match_text(needle)
            effective_allow_short = bool(allow_short_quote or citation.allow_short_quote)
            if len(norm_needle) < int(min_quote_chars) and not effective_allow_short:
                return VerifiedCitation(
                    doc=resolved_doc,
                    pages=list(citation.pages),
                    clause_ref=citation.clause_ref,
                    claimed_quote=citation.verbatim_quote,
                    verified=False,
                    verification_status="quote_too_short",
                    verified_quote=snippet,
                    verified_pages=matched_pages or existing_pages,
                    warning=(
                        f"UNVERIFIED CITATION: Quote {norm_needle!r} ({len(norm_needle)} chars) is shorter than "
                        f"minimum {min_quote_chars} chars required for verbatim verification "
                        "(set allow_short_quote=True to allow)."
                    ),
                )
            return VerifiedCitation(
                doc=resolved_doc,
                pages=list(citation.pages),
                clause_ref=citation.clause_ref,
                claimed_quote=citation.verbatim_quote,
                verified=True,
                verification_status="verified",
                verified_quote=snippet,
                verified_pages=matched_pages or existing_pages,
                warning=None,
            )

        # Page numbers verified, but no verbatim quote/clause supplied -> distinct `page_only` status (NOT verified)
        snippet = _extract_verbatim_snippet(pages_map[existing_pages[0]], "")
        return VerifiedCitation(
            doc=resolved_doc,
            pages=list(citation.pages),
            clause_ref=citation.clause_ref,
            claimed_quote="",
            verified=False,
            verification_status="page_only",
            verified_quote=snippet,
            verified_pages=existing_pages,
            warning=(
                f"PAGE-ONLY CITATION: Cited page(s) {existing_pages} exist in {resolved_doc!r}, "
                "but no verbatim_quote or clause_ref was provided to verify text proof."
            ),
        )


# ---------------------------------------------------------------------------
# SQLite Read-Only & Utility Helpers
# ---------------------------------------------------------------------------


def _open_readonly_sqlite(
    db_path: str | Path,
    *,
    timeout_s: float | None = DEFAULT_SQLITE_QUERY_TIMEOUT_S,
) -> sqlite3.Connection:
    return open_readonly_sqlite(db_path, timeout_s=timeout_s)


def _qident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _pick_col(available: set[str], candidates: Sequence[str]) -> str | None:
    lower_map = {c.lower(): c for c in available}
    for cand in candidates:
        if cand in available:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _get_table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (table,),
    ).fetchone()
    if not exists:
        raise ValueError(f"Table or view {table!r} does not exist in ledger database.")
    # Inspect schema via zero-row SELECT so zero PRAGMAs are required under strict read-only authorizers.
    cur = conn.execute(f"SELECT * FROM {_qident(table)} LIMIT 0")
    return [str(col[0]) for col in (cur.description or ())]


def _table_has_rowid(conn: sqlite3.Connection, table: str) -> bool:
    """Detect whether a SQLite relation exposes `rowid` (False for VIEWs and WITHOUT ROWID tables)."""
    row = conn.execute(
        "SELECT type, sql FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (table,),
    ).fetchone()
    if not row or str(row["type"]).lower() != "table":
        return False
    ddl = str(row["sql"] or "")
    if re.search(r"\bWITHOUT\s+ROWID\b", ddl, re.IGNORECASE):
        return False
    try:
        conn.execute(f"SELECT rowid FROM {_qident(table)} LIMIT 0").fetchall()
        return True
    except sqlite3.OperationalError:
        return False


def _select_all_sql(conn: sqlite3.Connection, table: str) -> str:
    if _table_has_rowid(conn, table):
        return f"SELECT rowid AS _rowid, * FROM {_qident(table)}"
    return f"SELECT NULL AS _rowid, * FROM {_qident(table)}"


def _fetch_bounded(
    cursor: sqlite3.Cursor,
    max_rows: int = DEFAULT_MAX_ROWS,
    *,
    truncate: bool = False,
) -> list[sqlite3.Row]:
    """Fetch rows with an explicit upper bound to prevent runaway memory usage."""
    cap = max(1, int(max_rows))
    rows = cursor.fetchmany(cap + 1)
    if len(rows) > cap:
        if truncate:
            return rows[:cap]
        raise RuntimeError(
            f"SQL query returned more than max_rows ({cap:,}); add filters or raise max_rows."
        )
    return rows


def _first_non_empty(*vals: Any, fallback: str) -> str:
    """Return stringified first value that is neither None nor empty string (preserves 0 / False)."""
    for v in vals:
        if v is not None and v != "":
            return str(v)
    return fallback


_RE_SQL_MUTATING = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|PRAGMA|REINDEX)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_literals(sql: str) -> str:
    """Single-pass SQL tokenizer replacing comments with spaces and quoted literals/idents cleanly.

    Because strings and comments are tokenized in one left-to-right pass, patterns like
    `WITH a AS (SELECT '--') DELETE FROM t` cannot mask `DELETE` inside a fake comment.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
        elif ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''")
        elif ch == '"':
            i += 1
            while i < n:
                if sql[i] == '"':
                    if i + 1 < n and sql[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append('""')
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _validate_readonly_select(sql: str) -> str:
    cleaned = (sql or "").strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    stripped = _strip_sql_comments_and_literals(cleaned).strip()
    # Allow a single optional trailing semicolon, reject multi-statement queries
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()
    if ";" in stripped:
        raise ValueError("Multiple SQL statements are not allowed in read-only audit rules.")
    upper = stripped.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Read-only audit SQL must begin with SELECT or WITH.")
    if _RE_SQL_MUTATING.search(stripped):
        raise ValueError(f"Forbidden mutating SQL keyword detected in query: {cleaned[:160]}")
    return cleaned.rstrip(";").strip()


def _validate_where_fragment(where_sql: str | None) -> str:
    if not where_sql or not str(where_sql).strip():
        return ""
    frag = str(where_sql).strip()
    stripped = _strip_sql_comments_and_literals(frag)
    if ";" in stripped or _RE_SQL_MUTATING.search(stripped):
        raise ValueError(f"Forbidden SQL in where_sql fragment: {frag[:120]}")
    return frag


_STRUCTURED_FILTER_OPS: dict[str, str] = {
    "=": "=",
    "==": "=",
    "eq": "=",
    "!=": "!=",
    "<>": "!=",
    "ne": "!=",
    "<": "<",
    "lt": "<",
    "<=": "<=",
    "le": "<=",
    "lte": "<=",
    ">": ">",
    "gt": ">",
    ">=": ">=",
    "ge": ">=",
    "gte": ">=",
    "like": "LIKE",
    "not_like": "NOT LIKE",
    "not like": "NOT LIKE",
}


def _build_structured_filters(
    filters: Any,
    valid_cols: set[str],
) -> tuple[str, list[Any]]:
    """Compile structured `filters: [{col, op, value}]` into parameterized SQL."""
    if not filters:
        return "", []
    if not isinstance(filters, list):
        raise ValueError("'filters' must be a list of {col, op, value} objects.")
    clauses: list[str] = []
    params: list[Any] = []
    for idx, f in enumerate(filters):
        if not isinstance(f, dict):
            raise ValueError(f"filters[{idx}] must be an object with 'col' and 'op'.")
        col = str(f.get("col") or "").strip()
        if not col or col not in valid_cols:
            raise ValueError(f"filters[{idx}]: unknown column {col!r}.")
        op_raw = str(f.get("op") or "=").strip().lower()
        qcol = _qident(col)
        if op_raw in ("is_null", "is null"):
            clauses.append(f"{qcol} IS NULL")
        elif op_raw in ("is_not_null", "is not null"):
            clauses.append(f"{qcol} IS NOT NULL")
        elif op_raw in ("in", "not_in", "not in"):
            vals = f.get("value")
            if not isinstance(vals, (list, tuple)) or not vals:
                raise ValueError(f"filters[{idx}]: operator {op_raw!r} requires a non-empty list 'value'.")
            sql_op = "IN" if op_raw == "in" else "NOT IN"
            placeholders = ", ".join("?" for _ in vals)
            clauses.append(f"{qcol} {sql_op} ({placeholders})")
            params.extend(vals)
        elif op_raw in _STRUCTURED_FILTER_OPS:
            if "value" not in f:
                raise ValueError(f"filters[{idx}]: operator {op_raw!r} requires 'value'.")
            clauses.append(f"{qcol} {_STRUCTURED_FILTER_OPS[op_raw]} ?")
            params.append(f["value"])
        else:
            raise ValueError(f"filters[{idx}]: unsupported filter operator {op_raw!r}.")
    return " AND ".join(clauses), params


def _compose_where_clause(
    filters: Any,
    where_sql: str | None,
    valid_cols: set[str],
) -> tuple[str, list[Any], bool]:
    """Return (where_clause_str, bound_params, used_raw_where_sql)."""
    filter_sql, params = _build_structured_filters(filters, valid_cols)
    where_frag = _validate_where_fragment(where_sql)
    parts: list[str] = []
    if filter_sql:
        parts.append(f"({filter_sql})")
    if where_frag:
        parts.append(f"({where_frag})")
    if not parts:
        return "", params, False
    return " WHERE " + " AND ".join(parts), params, bool(where_frag)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "" or isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", "").replace("$", "")
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError:
        return default


_parse_date = parse_common_date


def _row_to_jsonable_dict(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    d = dict(row) if not isinstance(row, dict) else dict(row)
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, bytes):
            out[k] = v.decode("utf-8", errors="replace")
        elif isinstance(v, (date, datetime)):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


def _extract_source_meta(raw: dict[str, Any], default_table: str) -> tuple[str, int | str | None]:
    src_file = str(
        raw.get("_source_file")
        or raw.get("source_file")
        or raw.get("filename")
        or default_table
        or "ledger"
    )
    src_row = raw.get("_source_row")
    if src_row is None:
        src_row = raw.get("source_row")
    if src_row is None:
        src_row = raw.get("_rowid")
    if src_row is None:
        src_row = raw.get("rowid")
    return src_file, src_row


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + str(key) + "}"


def _format_template(template: str, values: dict[str, Any]) -> str:
    try:
        return template.format_map(_SafeFormatDict(values))
    except Exception:
        return template


# ---------------------------------------------------------------------------
# Environment File, S1 Cache & System-1 Factory Helpers
# ---------------------------------------------------------------------------


_parse_env_file = parse_env_file


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class _S1ResultCache:
    """Optional persistent SQLite cache for System 1 rulebook calls."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS s1_cache (
                cache_key TEXT PRIMARY KEY,
                backend TEXT NOT NULL,
                model TEXT NOT NULL,
                mode TEXT NOT NULL,
                result_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    @staticmethod
    def make_key(
        backend: str,
        model: str,
        mode: str,
        question: str,
        item: str,
        choices: Any = None,
    ) -> str:
        payload = json.dumps(
            {
                "backend": backend,
                "model": model,
                "mode": mode,
                "question": question,
                "choices": choices,
                "item": item,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, tuple[float, dict[str, Any]]]:
        if not keys:
            return {}
        found: dict[str, tuple[float, dict[str, Any]]] = {}
        chunk = 400
        key_list = list(dict.fromkeys(keys))
        for i in range(0, len(key_list), chunk):
            sub = key_list[i : i + chunk]
            qmarks = ", ".join("?" for _ in sub)
            cur = self.conn.execute(
                f"SELECT cache_key, result_json FROM s1_cache WHERE cache_key IN ({qmarks})",
                sub,
            )
            for k, raw in cur.fetchall():
                try:
                    parsed = json.loads(raw)
                    found[str(k)] = (float(parsed["prob"]), dict(parsed["meta"]))
                except Exception:
                    continue
        return found

    def put_many(
        self,
        backend: str,
        model: str,
        mode: str,
        entries: Sequence[tuple[str, float, dict[str, Any]]],
    ) -> None:
        if not entries:
            return
        now = time.time()
        rows = [
            (k, backend, model, mode, json.dumps({"prob": prob, "meta": meta}, ensure_ascii=False), now)
            for k, prob, meta in entries
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO s1_cache (cache_key, backend, model, mode, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()


def _build_s1_client(
    s1_backend: str | System1Backend,
    env_file: str | Path | None = None,
    s1_client: System1Client | None = None,
) -> System1Client:
    if s1_client is not None:
        return s1_client
    if isinstance(s1_backend, System1Backend):
        return System1Client(backend=s1_backend)

    env_map = parse_env_file(env_file)
    bname = str(s1_backend or "gemini_decision_2").strip().lower()

    def _get(key: str) -> str | None:
        return env_map.get(key) or os.environ.get(key)

    if bname in ("gemini_decision_2", "decision2", "gemini"):
        api_key = _get("GEMINI_API_KEY") or _get("GOOGLE_API_KEY")
        base_url = _get("GEMINI_DECISION2_URL")
        return System1Client(backend="gemini_decision_2", api_key=api_key, base_url=base_url)
    if bname == "laya":
        base_url = _get("HARNESS_S1_URL") or _get("LAYA_BASE_URL")
        api_key = _get("LAYA_API_KEY")
        return System1Client(backend="laya", base_url=base_url, api_key=api_key)
    return System1Client(backend=bname)


def _estimate_s1_cost_usd(backend_name: str, input_tokens: int) -> float:
    b = (backend_name or "").lower()
    if b in ("laya", "heuristic", "disabled", "none"):
        return 0.0
    if b in ("gemini_decision_2", "decision2", "gemini"):
        rate = _safe_float(
            os.environ.get("GEMINI_DECISION2_COST_PER_1M_INPUT_TOKENS"),
            DEFAULT_GEMINI_D2_COST_PER_1M_INPUT,
        )
        return round((max(0, int(input_tokens)) / 1_000_000.0) * rate, 6)
    return 0.0


# ---------------------------------------------------------------------------
# Vendor Normalization & Entity Cluster Lookup (Duplicate Detector)
# ---------------------------------------------------------------------------

_CORP_SUFFIX_RE = re.compile(
    r"\b(?:inc|incorporated|llc|l\.l\.c|ltd|limited|corp|corporation|co|company|"
    r"lp|l\.p|llp|pllc|pc|p\.c|group|holdings|services|solutions|enterprises)\b\.?",
    re.IGNORECASE,
)


def normalize_vendor_name(name: Any) -> str:
    s = str(name or "").strip().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = _CORP_SUFFIX_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_invoice_token(val: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val or "").strip().lower())


def _text_similarity(a: str, b: str) -> float:
    sa = re.sub(r"\s+", " ", (a or "").strip().lower())
    sb = re.sub(r"\s+", " ", (b or "").strip().lower())
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    seq_sim = SequenceMatcher(None, sa, sb).ratio()
    ta = set(re.findall(r"[a-z0-9]+", sa))
    tb = set(re.findall(r"[a-z0-9]+", sb))
    jacc = (len(ta & tb) / len(ta | tb)) if (ta and tb) else 0.0
    return round(max(seq_sim, jacc), 4)


def _load_entity_clusters(
    conn: sqlite3.Connection,
    table: str,
    vendor_col: str | None,
    cluster_table: str = "_entity_clusters",
) -> dict[str, str]:
    """Load canonical vendor clusters from `_entity_clusters` if present in SQLite."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (cluster_table,),
    ).fetchone()
    if not exists:
        return {}
    cols = set(_get_table_columns(conn, cluster_table))
    raw_col = _pick_col(
        cols,
        ("raw_variant", "raw_name", "raw_value", "variant", "entity_name", "original_name", "alias", "vendor", "name", "value"),
    )
    canon_col = _pick_col(
        cols,
        ("canonical_name", "canonical", "cluster_name", "cluster_id", "canonical_entity", "normalized_name", "group_id"),
    )
    if not raw_col or not canon_col:
        return {}

    tbl_col = _pick_col(cols, ("table_name", "source_table", "table"))
    col_col = _pick_col(cols, ("column_name", "col_name", "column"))

    select_cols = [f"{_qident(raw_col)} AS _raw", f"{_qident(canon_col)} AS _canon"]
    if tbl_col:
        select_cols.append(f"{_qident(tbl_col)} AS _tbl")
    if col_col:
        select_cols.append(f"{_qident(col_col)} AS _col")

    mapping: dict[str, str] = {}
    for row in conn.execute(f"SELECT {', '.join(select_cols)} FROM {_qident(cluster_table)}"):
        if tbl_col and row["_tbl"] and str(row["_tbl"]).lower() != table.lower():
            continue
        if col_col and vendor_col and row["_col"] and str(row["_col"]).lower() != vendor_col.lower():
            continue
        raw_v = str(row["_raw"] or "").strip().lower()
        canon_v = str(row["_canon"] or "").strip().lower()
        if raw_v and canon_v:
            mapping[raw_v] = canon_v
    return mapping


# ---------------------------------------------------------------------------
# Rule Primitive Executors
# ---------------------------------------------------------------------------


def _execute_sql_assertion(
    conn: sqlite3.Connection,
    rule: AuditRule,
    citation: VerifiedCitation,
    *,
    default_max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[AuditFinding], int, int]:
    p = rule.params
    sql = _validate_readonly_select(str(p.get("sql") or p.get("query") or ""))
    sql_params = p.get("sql_params")
    source_table = str(p.get("source_table") or p.get("table") or "").strip()
    max_rows = max(1, int(p.get("max_rows") or default_max_rows))
    truncate = bool(p.get("truncate_on_max_rows", False))

    # Determine rows_scanned accurately
    rows_scanned = 0
    count_sql = p.get("count_sql")
    if count_sql:
        c_row = conn.execute(_validate_readonly_select(str(count_sql))).fetchone()
        rows_scanned = int(c_row[0]) if c_row and c_row[0] is not None else 0
    elif source_table:
        _get_table_columns(conn, source_table)
        c_row = conn.execute(f"SELECT COUNT(*) FROM {_qident(source_table)}").fetchone()
        rows_scanned = int(c_row[0]) if c_row else 0

    if isinstance(sql_params, dict):
        cur = conn.execute(sql, sql_params)
    elif isinstance(sql_params, (list, tuple)):
        cur = conn.execute(sql, tuple(sql_params))
    else:
        cur = conn.execute(sql)
    rows = _fetch_bounded(cur, max_rows=max_rows, truncate=truncate)

    if rows_scanned == 0:
        rows_scanned = len(rows)

    findings: list[AuditFinding] = []
    formula_tpl = str(p.get("formula_template") or "")
    summary_tpl = str(p.get("summary_template") or "")

    for idx, row in enumerate(rows, start=1):
        d = _row_to_jsonable_dict(row)
        raw_record = d
        if isinstance(d.get("raw_json"), str) and d["raw_json"].strip():
            try:
                parsed_raw = json.loads(d["raw_json"])
                if isinstance(parsed_raw, dict):
                    raw_record = parsed_raw
            except Exception:
                pass
        elif isinstance(d.get("raw_json"), dict):
            raw_record = d["raw_json"]

        id_col_hint = str(p.get("id_col") or "").strip()
        rec_id = _first_non_empty(
            d.get("record_id"),
            d.get(id_col_hint) if id_col_hint else None,
            d.get("id"),
            raw_record.get("record_id"),
            raw_record.get(id_col_hint) if id_col_hint else None,
            raw_record.get("id"),
            fallback=f"{rule.rule_id}_row_{idx}",
        )
        overcharge = round(_safe_float(d.get("overcharge_usd", d.get("exposure_usd", 0.0))), 2)
        formula = str(d.get("formula") or "").strip()
        if not formula:
            formula = (
                _format_template(formula_tpl, {**raw_record, **d})
                if formula_tpl
                else f"Deterministic SQL assertion ({rule.rule_id}) matched record {rec_id}; exposure=${overcharge:,.2f}"
            )
        summary = str(d.get("summary") or "").strip()
        if not summary:
            summary = (
                _format_template(summary_tpl, {**raw_record, **d})
                if summary_tpl
                else f"{rule.title}: record {rec_id} flagged for ${overcharge:,.2f}."
            )
        tbl = str(d.get("source_table") or source_table or "sql_query")
        src_file, src_row = _extract_source_meta(raw_record, tbl)
        if src_row is None and d.get("source_row") is not None:
            src_row = d.get("source_row")
        sev = str(d.get("severity") or rule.severity).lower()
        if sev not in VALID_SEVERITIES:
            sev = rule.severity
        conf = _safe_float(d.get("confidence"), 1.0)
        bucket = str(d.get("bucket") or BUCKET_HIGH_CONFIDENCE).upper()
        if bucket not in (BUCKET_HIGH_CONFIDENCE, BUCKET_NEEDS_REVIEW):
            bucket = BUCKET_HIGH_CONFIDENCE

        findings.append(
            AuditFinding(
                finding_id="",
                rule_id=rule.rule_id,
                rule_title=rule.title,
                category=rule.category,
                severity=sev,
                bucket=bucket,
                record_id=rec_id,
                source_table=tbl,
                source_file=src_file,
                source_row=src_row,
                overcharge_usd=overcharge,
                confidence=conf,
                formula=formula,
                summary=summary,
                citation=citation,
                raw_record=raw_record,
                s1_receipt=None,
            )
        )

    clean_count = max(0, rows_scanned - len(findings))
    return findings, rows_scanned, clean_count


def _execute_duplicate_detector(
    conn: sqlite3.Connection,
    rule: AuditRule,
    citation: VerifiedCitation,
    *,
    default_max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[AuditFinding], int, int]:
    p = rule.params
    table = str(p.get("table") or "").strip()
    if not table:
        raise ValueError(f"duplicate_detector rule {rule.rule_id!r} requires 'table'.")
    cols = _get_table_columns(conn, table)
    col_set = set(cols)

    id_col = p.get("id_col") or _pick_col(col_set, ("record_id", "id", "invoice_id", "line_id", "txn_id"))
    vendor_col = p.get("vendor_col") or _pick_col(col_set, ("vendor", "vendor_name", "payee", "supplier", "contractor"))
    amount_col = p.get("amount_col") or _pick_col(col_set, ("amount_usd", "amount", "total", "total_usd", "invoice_amount"))
    date_col = p.get("date_col") if "date_col" in p else _pick_col(col_set, ("invoice_date", "date", "txn_date", "post_date"))
    invoice_col = p.get("invoice_col") if "invoice_col" in p else _pick_col(col_set, ("invoice_number", "invoice_no", "inv_num", "reference"))
    desc_col = p.get("description_col") if "description_col" in p else _pick_col(col_set, ("description", "memo", "line_description", "notes"))

    if not amount_col or amount_col not in col_set:
        raise ValueError(f"duplicate_detector rule {rule.rule_id!r}: amount_col {amount_col!r} not in {table!r}.")
    for cname_key, cname_val in (
        ("id_col", p.get("id_col")),
        ("vendor_col", vendor_col),
        ("date_col", p.get("date_col")),
        ("invoice_col", p.get("invoice_col")),
        ("description_col", p.get("description_col")),
    ):
        if cname_val and cname_val not in col_set:
            raise ValueError(
                f"duplicate_detector rule {rule.rule_id!r}: {cname_key} {cname_val!r} not in {table!r}."
            )

    use_clusters = bool(p.get("use_entity_clusters", True))
    cluster_table = str(p.get("entity_cluster_table") or "_entity_clusters")
    cluster_map = _load_entity_clusters(conn, table, vendor_col, cluster_table) if use_clusters else {}

    amt_tol_usd = float(p.get("amount_tolerance_usd", 0.01))
    amt_tol_pct = float(p.get("amount_tolerance_pct", 0.0))
    date_window_days = p.get("date_window_days", 30)
    date_window = int(date_window_days) if date_window_days is not None else None
    fuzzy_threshold = float(p.get("fuzzy_threshold", 0.80))
    high_threshold = float(p.get("high_threshold", 0.90))
    min_amount = float(p.get("min_amount_usd", 0.01))
    include_negative = bool(p.get("include_negative_amounts", False))
    max_rows = max(1, int(p.get("max_rows") or default_max_rows))
    truncate = bool(p.get("truncate_on_max_rows", False))

    where_clause, where_params, used_raw_where = _compose_where_clause(
        p.get("filters"), p.get("where_sql"), col_set
    )
    sql = _select_all_sql(conn, table) + where_clause
    if used_raw_where:
        set_readonly_authorizer(conn, allowed_tables={table})
    try:
        cur = conn.execute(sql, where_params)
        raw_rows = [_row_to_jsonable_dict(r) for r in _fetch_bounded(cur, max_rows=max_rows, truncate=truncate)]
    finally:
        if used_raw_where:
            set_readonly_authorizer(conn, allowed_tables=None)
    rows_scanned = len(raw_rows)

    # Prepare normalized record representations
    records: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows, start=1):
        amt = _safe_float(r.get(amount_col), 0.0)
        if include_negative:
            if abs(amt) < min_amount:
                continue
        else:
            # Skip negative credit memos / refunds by default so credits are never flagged as positive overcharges
            if amt < min_amount:
                continue
        raw_vendor = str(r.get(vendor_col) or "").strip() if vendor_col else ""
        cluster_key = cluster_map.get(raw_vendor.lower()) if raw_vendor else None
        norm_vendor = cluster_key if cluster_key else normalize_vendor_name(raw_vendor)
        inv_raw = str(r.get(invoice_col) or "").strip() if invoice_col and invoice_col in col_set else ""
        desc_raw = str(r.get(desc_col) or "").strip() if desc_col and desc_col in col_set else ""
        dt = _parse_date(r.get(date_col)) if date_col and date_col in col_set else None
        rec_id = _first_non_empty(
            r.get(id_col) if id_col else None,
            r.get("_rowid"),
            fallback=f"{rule.rule_id}_row_{idx}",
        )
        records.append(
            {
                "rec_id": rec_id,
                "rowid": r.get("_rowid"),
                "amount": amt,
                "raw_vendor": raw_vendor,
                "norm_vendor": norm_vendor,
                "used_cluster": bool(cluster_key),
                "inv_raw": inv_raw,
                "inv_norm": _normalize_invoice_token(inv_raw),
                "desc_raw": desc_raw,
                "date": dt,
                "raw": {k: v for k, v in r.items() if k != "_rowid"},
                "source_rowid": r.get("_rowid"),
            }
        )

    # Sort deterministically by date (earliest first), then record_id so earliest is canonical original
    records.sort(key=lambda x: (x["date"] or date.max, str(x["rec_id"]), int(x["rowid"] or 0)))

    # Group by normalized vendor (or single bucket if no vendor_col)
    by_vendor: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_vendor.setdefault(rec["norm_vendor"], []).append(rec)

    findings: list[AuditFinding] = []
    flagged_ids: set[str] = set()

    for vendor_key, group in by_vendor.items():
        if len(group) < 2:
            continue
        anchors: list[dict[str, Any]] = []
        for cand in group:
            best_match: tuple[float, str, dict[str, Any], dict[str, Any]] | None = None
            for orig in anchors:
                amt_diff = abs(cand["amount"] - orig["amount"])
                allowed_diff = max(amt_tol_usd, abs(orig["amount"]) * amt_tol_pct)
                if amt_diff > allowed_diff + 1e-9:
                    continue

                day_diff: int | None = None
                if date_window is not None and date_col:
                    # Do NOT bypass date_window when either date is NULL/unparseable
                    if cand["date"] is None or orig["date"] is None:
                        continue
                    day_diff = abs((cand["date"] - orig["date"]).days)
                    if day_diff > date_window:
                        continue

                inv_exact = bool(cand["inv_norm"] and orig["inv_norm"] and cand["inv_norm"] == orig["inv_norm"])
                inv_sim = (
                    1.0
                    if inv_exact
                    else _text_similarity(cand["inv_norm"], orig["inv_norm"])
                    if (cand["inv_norm"] and orig["inv_norm"])
                    else 0.0
                )
                desc_sim = (
                    _text_similarity(cand["desc_raw"], orig["desc_raw"])
                    if (cand["desc_raw"] and orig["desc_raw"])
                    else 0.0
                )
                best_text_sim = max(inv_sim, desc_sim)

                # Determine match kind & calibrated confidence
                match_kind = ""
                score = 0.0
                if inv_exact and amt_diff <= amt_tol_usd + 1e-9:
                    match_kind = "exact_invoice_and_amount"
                    score = 1.0
                elif inv_exact:
                    match_kind = "exact_invoice_near_amount"
                    score = 0.95
                elif amt_diff <= amt_tol_usd + 1e-9 and best_text_sim >= high_threshold:
                    match_kind = "near_duplicate_high_similarity"
                    score = round(min(0.98, 0.85 + 0.13 * best_text_sim), 4)
                elif best_text_sim >= fuzzy_threshold:
                    match_kind = "fuzzy_duplicate"
                    score = round(min(0.89, 0.55 + 0.35 * best_text_sim), 4)
                elif (
                    amt_diff <= amt_tol_usd + 1e-9
                    and not cand["inv_norm"]
                    and not orig["inv_norm"]
                    and not cand["desc_raw"]
                    and not orig["desc_raw"]
                    and (day_diff is None or day_diff <= (date_window if date_window is not None else 7))
                ):
                    match_kind = "same_vendor_amount_window"
                    score = 0.82
                else:
                    continue

                details = {
                    "amt_diff": round(amt_diff, 2),
                    "day_diff": day_diff,
                    "inv_sim": round(inv_sim, 4),
                    "desc_sim": round(desc_sim, 4),
                    "match_kind": match_kind,
                }
                if best_match is None or score > best_match[0]:
                    best_match = (score, match_kind, orig, details)

            if best_match is None:
                anchors.append(cand)
                continue

            score, match_kind, orig, details = best_match
            bucket = BUCKET_HIGH_CONFIDENCE if score >= high_threshold else BUCKET_NEEDS_REVIEW
            flagged_ids.add(cand["rec_id"])
            # Preserve sign instead of turning negative credit memos into positive overcharges
            overcharge = round(cand["amount"], 2)
            src_file, src_row = _extract_source_meta(cand["raw"], table)
            if src_row is None:
                src_row = cand["source_rowid"]

            day_str = f"{details['day_diff']}d apart" if details["day_diff"] is not None else "date N/A"
            cluster_note = " (via _entity_clusters)" if (cand["used_cluster"] or orig["used_cluster"]) else ""
            formula = (
                f"duplicate_of={orig['rec_id']} | vendor_norm='{vendor_key}'{cluster_note} | "
                f"dup_amt=${cand['amount']:,.2f} vs orig_amt=${orig['amount']:,.2f} (delta=${details['amt_diff']:,.2f}) | "
                f"{day_str} | inv_sim={details['inv_sim']:.2f}, desc_sim={details['desc_sim']:.2f} "
                f"-> {match_kind} (overcharge=${overcharge:,.2f})"
            )
            summary = (
                f"Potential {match_kind.replace('_', ' ')}: {cand['rec_id']} (${cand['amount']:,.2f}, "
                f"vendor '{cand['raw_vendor']}', inv '{cand['inv_raw'] or 'N/A'}') duplicates "
                f"{orig['rec_id']} (${orig['amount']:,.2f}, inv '{orig['inv_raw'] or 'N/A'}', {day_str})."
            )
            raw_snap = dict(cand["raw"])
            raw_snap["_matched_original_id"] = orig["rec_id"]
            raw_snap["_matched_original_invoice"] = orig["inv_raw"]
            raw_snap["_matched_original_date"] = orig["date"].isoformat() if orig["date"] else None
            raw_snap["_duplicate_metrics"] = details

            findings.append(
                AuditFinding(
                    finding_id="",
                    rule_id=rule.rule_id,
                    rule_title=rule.title,
                    category=rule.category,
                    severity=rule.severity,
                    bucket=bucket,
                    record_id=cand["rec_id"],
                    source_table=table,
                    source_file=src_file,
                    source_row=src_row,
                    overcharge_usd=overcharge,
                    confidence=score,
                    formula=formula,
                    summary=summary,
                    citation=citation,
                    raw_record=raw_snap,
                    s1_receipt=None,
                )
            )

    clean_count = max(0, rows_scanned - len(findings))
    return findings, rows_scanned, clean_count


def _execute_s1_semantic_filter(
    conn: sqlite3.Connection,
    rule: AuditRule,
    citation: VerifiedCitation,
    s1_client: System1Client | None,
    *,
    default_max_rows: int = DEFAULT_MAX_ROWS,
    dry_run: bool = False,
    max_cost_usd: float | None = None,
    cumulative_cost_usd: float = 0.0,
    s1_cache: _S1ResultCache | None = None,
    backend_label: str = "gemini_decision_2",
) -> tuple[list[AuditFinding], int, int, int, int, float]:
    p = rule.params
    candidate_sql = p.get("candidate_sql") or p.get("sql")
    table = str(p.get("table") or p.get("source_table") or "").strip()
    max_rows = max(1, int(p.get("max_rows") or default_max_rows))
    truncate = bool(p.get("truncate_on_max_rows", False))
    max_items = max(1, int(p.get("max_items", DEFAULT_S1_MAX_ITEMS)))

    if candidate_sql:
        sql = _validate_readonly_select(str(candidate_sql))
        cur = conn.execute(sql)
        rows = [_row_to_jsonable_dict(r) for r in _fetch_bounded(cur, max_rows=max_rows, truncate=truncate)]
        if table:
            _get_table_columns(conn, table)
            total_scanned = int(conn.execute(f"SELECT COUNT(*) FROM {_qident(table)}").fetchone()[0])
        elif p.get("count_sql"):
            total_scanned = int(conn.execute(_validate_readonly_select(str(p["count_sql"]))).fetchone()[0])
        else:
            total_scanned = len(rows)
    elif table:
        col_set = set(_get_table_columns(conn, table))
        where_clause, where_params, used_raw_where = _compose_where_clause(
            p.get("filters"), p.get("where_sql"), col_set
        )
        total_scanned = int(conn.execute(f"SELECT COUNT(*) FROM {_qident(table)}").fetchone()[0])
        sql = _select_all_sql(conn, table) + where_clause
        if used_raw_where:
            set_readonly_authorizer(conn, allowed_tables={table})
        try:
            cur = conn.execute(sql, where_params)
            rows = [_row_to_jsonable_dict(r) for r in _fetch_bounded(cur, max_rows=max_rows, truncate=truncate)]
        finally:
            if used_raw_where:
                set_readonly_authorizer(conn, allowed_tables=None)
    else:
        raise ValueError(f"s1_semantic_filter rule {rule.rule_id!r} requires 'candidate_sql' or 'table'.")

    if not rows:
        return [], total_scanned, total_scanned, 0, 0, 0.0

    id_col = p.get("id_col")
    amount_col = p.get("amount_col")
    item_template = p.get("item_template")
    text_cols = p.get("text_cols")
    batch_size = max(1, int(p.get("batch_size", 32)))
    high_threshold = float(p.get("high_threshold", 0.85))
    review_threshold = float(p.get("review_threshold", 0.35))
    s1_mode = str(p.get("s1_mode") or ("choice" if p.get("choices") else "noul")).strip().lower()

    if s1_mode == "choice":
        choices = p.get("choices")
        if not choices:
            raise ValueError(f"s1_semantic_filter choice rule {rule.rule_id!r} requires 'choices'.")
        flag_choices_raw = p.get("flag_choices") or p.get("positive_choices") or []
        flag_choices = {str(c) for c in flag_choices_raw if str(c).strip()}
        if not flag_choices:
            raise ValueError(
                f"s1_semantic_filter choice rule {rule.rule_id!r} requires non-empty 'flag_choices' (or 'positive_choices')."
            )
        prompt_text = str(p.get("question") or p.get("s1_question") or p.get("statement") or rule.title)
    else:
        choices = None
        flag_choices = set()
        prompt_text = str(p.get("statement") or p.get("s1_statement") or p.get("question") or rule.title)

    items: list[str] = []
    for r in rows:
        if item_template:
            items.append(_format_template(str(item_template), r))
        elif isinstance(text_cols, list) and text_cols:
            parts = [f"{c}: {r.get(c, '')}" for c in text_cols if r.get(c) not in (None, "")]
            items.append(" | ".join(parts))
        else:
            parts = [
                f"{k}: {v}"
                for k, v in r.items()
                if not str(k).startswith("_") and v not in (None, "")
            ]
            items.append(" | ".join(parts))

    # Deduplicate identical rendered item texts so recurring ledger descriptions
    # are scored by System-1 exactly ONCE and fanned back to every matching row.
    unique_items: list[str] = []
    text_to_uidx: dict[str, int] = {}
    row_to_uidx: list[int] = []
    for it in items:
        uidx = text_to_uidx.get(it)
        if uidx is None:
            uidx = len(unique_items)
            text_to_uidx[it] = uidx
            unique_items.append(it)
        row_to_uidx.append(uidx)

    if len(unique_items) > max_items:
        raise RuntimeError(
            f"s1_semantic_filter rule {rule.rule_id!r} selected {len(unique_items):,} unique candidates "
            f"({len(rows):,} rows), exceeding max_items={max_items:,}. Narrow candidate_sql/where_sql or raise max_items."
        )
    if len(rows) > 1 and len(unique_items) == 1:
        only_txt = unique_items[0].strip()
        if not only_txt:
            raise ValueError(
                f"s1_semantic_filter rule {rule.rule_id!r} rendered all {len(rows):,} rows to an empty string; "
                "verify candidate_sql selects all columns referenced by item_template."
            )
        if item_template:
            tpl_fields = _extract_template_fields(str(item_template))
            if tpl_fields and all(r.get(f) in (None, "") for f in tpl_fields for r in rows[:5]):
                raise ValueError(
                    f"s1_semantic_filter rule {rule.rule_id!r} item_template columns {tpl_fields} are missing or empty "
                    f"across all {len(rows):,} candidate rows; include them in candidate_sql."
                )

    backend_name = (
        getattr(s1_client.backend, "name", backend_label) if s1_client is not None else backend_label
    )
    model_name = (
        getattr(s1_client.backend, "model", backend_name) if s1_client is not None else backend_name
    )

    # Dry-run: validate query, unique candidate count, and budget cap with ZERO S1 API calls
    if dry_run:
        est_tokens = sum(max(32, (len(it) + len(prompt_text)) // 4 + 32) for it in unique_items)
        est_cost = _estimate_s1_cost_usd(backend_name, est_tokens)
        if max_cost_usd is not None and (cumulative_cost_usd + est_cost > max_cost_usd + 1e-12):
            raise RuntimeError(
                f"S1 dry-run cost budget exceeded for rule {rule.rule_id!r}: "
                f"estimated=${cumulative_cost_usd + est_cost:.6f} > max_cost_usd=${max_cost_usd:.6f}"
            )
        return [], total_scanned, total_scanned, 0, 0, 0.0

    assert s1_client is not None

    # Check optional SQLite S1 cache before sending paid API requests (over unique_items only)
    cache_keys: list[str] = []
    cached_map: dict[str, tuple[float, dict[str, Any]]] = {}
    if s1_cache is not None:
        cache_keys = [
            s1_cache.make_key(backend_name, model_name, s1_mode, prompt_text, it, choices=choices)
            for it in unique_items
        ]
        cached_map = s1_cache.get_many(cache_keys)

    miss_uindices = [u for u in range(len(unique_items)) if not cache_keys or cache_keys[u] not in cached_map]
    miss_items = [unique_items[u] for u in miss_uindices]

    if miss_items and max_cost_usd is not None:
        est_miss_tokens = sum(max(32, (len(it) + len(prompt_text)) // 4 + 32) for it in miss_items)
        est_miss_cost = _estimate_s1_cost_usd(backend_name, est_miss_tokens)
        if cumulative_cost_usd > max_cost_usd + 1e-12 or (cumulative_cost_usd + est_miss_cost > max_cost_usd + 1e-12):
            raise RuntimeError(
                f"S1 cost budget exceeded for rule {rule.rule_id!r}: "
                f"spent=${cumulative_cost_usd:.6f} + est=${est_miss_cost:.6f} > max_cost_usd=${max_cost_usd:.6f}"
            )

    tokens_before = s1_client.stats.input_tokens
    scored_before = s1_client.stats.items_scored

    miss_results: list[tuple[float, dict[str, Any]]] = []
    if miss_items:
        if s1_mode == "choice":
            results = s1_client.classify_batch(miss_items, choices=choices, question=prompt_text, batch_size=batch_size)
            for res in results:
                if res.probabilities:
                    prob = min(1.0, sum(float(res.probabilities.get(fc, 0.0)) for fc in flag_choices))
                else:
                    prob = res.answer_confidence if res.choice in flag_choices else 0.0
                miss_results.append(
                    (
                        round(float(prob), 4),
                        {
                            "mode": "choice",
                            "choice": res.choice,
                            "probabilities": res.probabilities,
                            "answer_confidence": round(float(res.answer_confidence), 4),
                        },
                    )
                )
        else:
            results_noul = s1_client.noul_batch(miss_items, statement=prompt_text, batch_size=batch_size)
            for res in results_noul:
                miss_results.append(
                    (
                        round(float(res.probability), 4),
                        {
                            "mode": "noul",
                            "confidence": round(float(res.confidence), 4),
                        },
                    )
                )

        if s1_cache is not None:
            to_store = [
                (cache_keys[uidx], prob, meta)
                for uidx, (prob, meta) in zip(miss_uindices, miss_results)
            ]
            s1_cache.put_many(backend_name, model_name, s1_mode, to_store)

    # Reassemble full ordered results from unique cache hits + misses back to every row
    miss_lookup = {uidx: val for uidx, val in zip(miss_uindices, miss_results)}
    unique_probs_and_meta: list[tuple[float, dict[str, Any]]] = []
    for u in range(len(unique_items)):
        if u in miss_lookup:
            unique_probs_and_meta.append(miss_lookup[u])
        else:
            unique_probs_and_meta.append(cached_map[cache_keys[u]])
    probs_and_meta = [unique_probs_and_meta[uidx] for uidx in row_to_uidx]

    delta_tokens = max(0, s1_client.stats.input_tokens - tokens_before)
    delta_scored = max(0, s1_client.stats.items_scored - scored_before)
    rule_cost = _estimate_s1_cost_usd(backend_name, delta_tokens)
    per_item_tokens = int(round(delta_tokens / max(1, len(miss_items) or len(unique_items))))
    per_item_cost = round(rule_cost / max(1, len(miss_items) or len(unique_items)), 6)

    findings: list[AuditFinding] = []
    clean_candidates = 0
    tbl_label = table or "candidate_query"

    for idx, (r, item_text, (prob, extra_meta)) in enumerate(zip(rows, items, probs_and_meta), start=1):
        if prob >= high_threshold:
            bucket = BUCKET_HIGH_CONFIDENCE
        elif prob >= review_threshold:
            bucket = BUCKET_NEEDS_REVIEW
        else:
            clean_candidates += 1
            continue

        rec_id = _first_non_empty(
            r.get(id_col) if id_col else None,
            r.get("record_id"),
            r.get("id"),
            r.get("_rowid"),
            fallback=f"{rule.rule_id}_cand_{idx}",
        )
        amt_val = 0.0
        if amount_col and amount_col in r:
            amt_val = _safe_float(r.get(amount_col), 0.0)
        else:
            for cand_col in ("overcharge_usd", "exposure_usd", "amount_usd", "amount", "total_usd", "total"):
                if cand_col in r and r.get(cand_col) is not None:
                    amt_val = _safe_float(r.get(cand_col), 0.0)
                    break
        overcharge = round(abs(amt_val), 2)
        src_file, src_row = _extract_source_meta(r, tbl_label)

        threshold_expr = (
            f"P={prob:.4f} >= {high_threshold:.2f} -> {BUCKET_HIGH_CONFIDENCE}"
            if bucket == BUCKET_HIGH_CONFIDENCE
            else f"{review_threshold:.2f} <= P={prob:.4f} < {high_threshold:.2f} -> {BUCKET_NEEDS_REVIEW}"
        )
        formula = (
            f"Deterministic exposure=${overcharge:,.2f} (from {amount_col or 'amount'}) | "
            f"System-1 ({backend_name}/{model_name}) {extra_meta['mode']}: {threshold_expr}"
        )
        summary_tpl = str(p.get("summary_template") or "")
        if summary_tpl:
            summary = _format_template(
                summary_tpl,
                {**r, "record_id": rec_id, "overcharge_usd": overcharge, "probability": prob, "bucket": bucket},
            )
        else:
            preview = item_text[:160] + ("..." if len(item_text) > 160 else "")
            summary = f"{rule.title} [{bucket}, p={prob:.2f}]: {preview}"

        raw_clean = {k: v for k, v in r.items() if k != "_rowid"}
        s1_receipt = {
            "backend": backend_name,
            "model": model_name,
            "probability": prob,
            "bucket": bucket,
            "high_threshold": high_threshold,
            "review_threshold": review_threshold,
            "input_tokens_est": per_item_tokens,
            "est_cost_usd": per_item_cost,
            **extra_meta,
        }

        findings.append(
            AuditFinding(
                finding_id="",
                rule_id=rule.rule_id,
                rule_title=rule.title,
                category=rule.category,
                severity=rule.severity,
                bucket=bucket,
                record_id=rec_id,
                source_table=tbl_label,
                source_file=src_file,
                source_row=src_row,
                overcharge_usd=overcharge,
                confidence=prob,
                formula=formula,
                summary=summary,
                citation=citation,
                raw_record=raw_clean,
                s1_receipt=s1_receipt,
            )
        )

    # Pre-filtered non-candidate rows + S1-cleared candidates are clean
    non_candidate_clean = max(0, total_scanned - len(rows))
    total_clean = non_candidate_clean + clean_candidates
    return findings, total_scanned, total_clean, delta_scored, delta_tokens, rule_cost


def _execute_cross_table_deadline(
    conn: sqlite3.Connection,
    rule: AuditRule,
    citation: VerifiedCitation,
    *,
    default_max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[AuditFinding], int, int]:
    p = rule.params
    left_table = str(p.get("left_table") or "").strip()
    right_table = str(p.get("right_table") or "").strip()
    left_join_col = str(p.get("left_join_col") or "").strip()
    right_join_col = str(p.get("right_join_col") or "").strip()
    left_date_col = str(p.get("left_date_col") or "").strip()
    right_date_col = str(p.get("right_date_col") or "").strip()
    max_days = float(p.get("max_days", 0))
    max_rows = max(1, int(p.get("max_rows") or default_max_rows))
    truncate = bool(p.get("truncate_on_max_rows", False))

    if not all([left_table, right_table, left_join_col, right_join_col, left_date_col, right_date_col]):
        raise ValueError(
            f"cross_table_deadline rule {rule.rule_id!r} requires left_table, right_table, "
            "left_join_col, right_join_col, left_date_col, right_date_col."
        )

    left_cols = set(_get_table_columns(conn, left_table))
    right_cols = set(_get_table_columns(conn, right_table))
    for col_name, col_set, tbl in (
        (left_join_col, left_cols, left_table),
        (left_date_col, left_cols, left_table),
        (right_join_col, right_cols, right_table),
        (right_date_col, right_cols, right_table),
    ):
        if col_name not in col_set:
            raise ValueError(f"Column {col_name!r} not found in table {tbl!r}.")

    id_col = p.get("id_col") or _pick_col(left_cols, ("record_id", "id", "co_id", "claim_id"))
    exposure_col = p.get("exposure_col") or p.get("amount_col")
    offset_col = p.get("offset_col")
    min_exposure = float(p.get("min_exposure_usd", 0.0))
    direction = str(p.get("direction") or "left_after_right").strip().lower()
    aggregate_right = str(p.get("aggregate_right") or "earliest").strip().lower()
    flag_missing_date = bool(p.get("flag_missing_date", False))

    l_where_clause, l_params, l_used_raw = _compose_where_clause(
        p.get("left_filters"), p.get("left_where_sql"), left_cols
    )
    r_where_clause, r_params, r_used_raw = _compose_where_clause(
        p.get("right_filters"), p.get("right_where_sql"), right_cols
    )

    l_sql = _select_all_sql(conn, left_table) + l_where_clause
    r_sql = _select_all_sql(conn, right_table) + r_where_clause

    if l_used_raw:
        set_readonly_authorizer(conn, allowed_tables={left_table})
    try:
        l_cur = conn.execute(l_sql, l_params)
        left_rows = [_row_to_jsonable_dict(r) for r in _fetch_bounded(l_cur, max_rows=max_rows, truncate=truncate)]
    finally:
        if l_used_raw:
            set_readonly_authorizer(conn, allowed_tables=None)

    if r_used_raw:
        set_readonly_authorizer(conn, allowed_tables={right_table})
    try:
        r_cur = conn.execute(r_sql, r_params)
        right_rows = [_row_to_jsonable_dict(r) for r in _fetch_bounded(r_cur, max_rows=max_rows, truncate=truncate)]
    finally:
        if r_used_raw:
            set_readonly_authorizer(conn, allowed_tables=None)

    rows_scanned = len(left_rows)

    # Index right rows by normalized join key
    right_by_key: dict[str, list[tuple[date, dict[str, Any]]]] = {}
    for rr in right_rows:
        jkey = str(rr.get(right_join_col) or "").strip()
        rdt = _parse_date(rr.get(right_date_col))
        if not jkey or rdt is None:
            continue
        right_by_key.setdefault(jkey, []).append((rdt, rr))

    for lst in right_by_key.values():
        lst.sort(key=lambda pair: pair[0])

    findings: list[AuditFinding] = []
    flagged_left_indices: set[int] = set()
    for left_idx, lr in enumerate(left_rows, start=1):
        jkey = str(lr.get(left_join_col) or "").strip()
        if not jkey or jkey not in right_by_key:
            continue
        candidates_right = right_by_key[jkey]
        if aggregate_right == "earliest":
            selected_right = [candidates_right[0]]
        elif aggregate_right == "latest":
            selected_right = [candidates_right[-1]]
        else:
            selected_right = candidates_right

        ldt = _parse_date(lr.get(left_date_col))
        rec_id = _first_non_empty(
            lr.get(id_col) if id_col else None,
            lr.get("_rowid"),
            fallback=f"{rule.rule_id}_row_{left_idx}",
        )

        base_exp = _safe_float(lr.get(exposure_col), 0.0) if exposure_col else 0.0
        off_exp = _safe_float(lr.get(offset_col), 0.0) if offset_col else 0.0
        overcharge = round(max(0.0, base_exp - off_exp), 2) if offset_col else round(abs(base_exp), 2)

        for rdt, rr in selected_right:
            if ldt is None:
                if not flag_missing_date:
                    continue
                if overcharge < min_exposure:
                    continue
                src_file, src_row = _extract_source_meta(lr, left_table)
                if src_row is None:
                    src_row = lr.get("_rowid")
                formula = (
                    f"{left_table}.{left_date_col} IS NULL while {right_table}.{right_date_col}={rdt.isoformat()} "
                    f"(join_key={jkey!r}, max_days={max_days:g}); exposure=${overcharge:,.2f}"
                )
                summary = (
                    f"{rec_id}: Missing required date ({left_date_col}) for event on {rdt.isoformat()} "
                    f"(ref {jkey}; max {max_days:g} days). Exposure ${overcharge:,.2f}."
                )
                raw_snap = {k: v for k, v in lr.items() if k != "_rowid"}
                raw_snap["_joined_right_record"] = {k: v for k, v in rr.items() if k != "_rowid"}
                flagged_left_indices.add(left_idx)
                findings.append(
                    AuditFinding(
                        finding_id="",
                        rule_id=rule.rule_id,
                        rule_title=rule.title,
                        category=rule.category,
                        severity=rule.severity,
                        bucket=BUCKET_HIGH_CONFIDENCE,
                        record_id=rec_id,
                        source_table=left_table,
                        source_file=src_file,
                        source_row=src_row,
                        overcharge_usd=overcharge,
                        confidence=1.0,
                        formula=formula,
                        summary=summary,
                        citation=citation,
                        raw_record=raw_snap,
                        s1_receipt=None,
                    )
                )
                break

            if direction == "right_after_left":
                lag_days = (rdt - ldt).days
            elif direction == "abs":
                lag_days = abs((ldt - rdt).days)
            else:
                lag_days = (ldt - rdt).days

            if lag_days > max_days:
                if overcharge < min_exposure:
                    continue
                over_by = lag_days - max_days
                src_file, src_row = _extract_source_meta(lr, left_table)
                if src_row is None:
                    src_row = lr.get("_rowid")
                exp_calc = (
                    f"max(0, ${base_exp:,.2f} - ${off_exp:,.2f}) = ${overcharge:,.2f}"
                    if offset_col
                    else f"${overcharge:,.2f}"
                )
                if direction == "right_after_left":
                    diff_expr = (
                        f"{right_table}.{right_date_col} ({rdt.isoformat()}) - "
                        f"{left_table}.{left_date_col} ({ldt.isoformat()})"
                    )
                    span_str = f"{ldt.isoformat()} -> {rdt.isoformat()}"
                elif direction == "abs":
                    diff_expr = (
                        f"|{left_table}.{left_date_col} ({ldt.isoformat()}) - "
                        f"{right_table}.{right_date_col} ({rdt.isoformat()})|"
                    )
                    span_str = f"{ldt.isoformat()} <-> {rdt.isoformat()}"
                else:
                    diff_expr = (
                        f"{left_table}.{left_date_col} ({ldt.isoformat()}) - "
                        f"{right_table}.{right_date_col} ({rdt.isoformat()})"
                    )
                    span_str = f"{rdt.isoformat()} -> {ldt.isoformat()}"

                formula = (
                    f"{diff_expr} = {lag_days} days > "
                    f"max_days ({max_days:g}) [{over_by:g} days late, ref={jkey}]; exposure = {exp_calc}"
                )
                summary = (
                    f"{rec_id} (ref {jkey}): {lag_days}-day lag ({span_str}) "
                    f"exceeds {max_days:g}-day deadline by {over_by:g} days; exposure ${overcharge:,.2f}."
                )
                raw_snap = {k: v for k, v in lr.items() if k != "_rowid"}
                raw_snap["_joined_right_record"] = {k: v for k, v in rr.items() if k != "_rowid"}
                raw_snap["_deadline_lag_days"] = lag_days
                raw_snap["_deadline_max_days"] = max_days
                flagged_left_indices.add(left_idx)
                findings.append(
                    AuditFinding(
                        finding_id="",
                        rule_id=rule.rule_id,
                        rule_title=rule.title,
                        category=rule.category,
                        severity=rule.severity,
                        bucket=BUCKET_HIGH_CONFIDENCE,
                        record_id=rec_id,
                        source_table=left_table,
                        source_file=src_file,
                        source_row=src_row,
                        overcharge_usd=overcharge,
                        confidence=1.0,
                        formula=formula,
                        summary=summary,
                        citation=citation,
                        raw_record=raw_snap,
                        s1_receipt=None,
                    )
                )
                if aggregate_right != "all":
                    break

    clean_count = max(0, rows_scanned - len(flagged_left_indices))
    return findings, rows_scanned, clean_count


# ---------------------------------------------------------------------------
# Main Orchestrator: `run_rulebook_audit`
# ---------------------------------------------------------------------------


def _compute_receipt_sha256(
    rulebook: Rulebook,
    s1_backend: str,
    records_scanned: int,
    totals: dict[str, Any],
    rule_summaries: list[RuleRunSummary],
    findings: list[AuditFinding],
    *,
    ledger_sha256: str = "",
) -> str:
    canonical = {
        "schema_version": rulebook.schema_version,
        "rulebook_id": rulebook.rulebook_id,
        "domain": rulebook.domain,
        "title": rulebook.title,
        "ledger_sha256": ledger_sha256,
        "s1_backend": s1_backend,
        "records_scanned": records_scanned,
        "totals": totals,
        "rulebook_definitions": [
            {
                "rule_id": r.rule_id,
                "category": r.category,
                "severity": r.severity,
                "check_type": r.check_type,
                "enabled": r.enabled,
                "params": r.params,
                "contract_citation": r.contract_citation.to_dict(),
            }
            for r in rulebook.rules
        ],
        "rules": [
            {
                k: v
                for k, v in rs.to_dict().items()
                if k != "runtime_ms"
            }
            for rs in rule_summaries
        ],
        "findings": [f.to_dict() for f in findings],
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_rulebook_audit(
    rulebook_path: str | Path | dict[str, Any] | Rulebook,
    ledger_db: str | Path,
    docs_path: str | Path | None = None,
    s1_backend: str | System1Backend = "gemini_decision_2",
    env_file: str | Path | None = None,
    s1_client: System1Client | None = None,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
    query_timeout_s: float = DEFAULT_SQLITE_QUERY_TIMEOUT_S,
    max_cost_usd: float | None = None,
    dry_run: bool = False,
    s1_cache_db: str | Path | None = None,
) -> AuditReport:
    """Execute a declarative rulebook deterministically over a SQLite ledger + PDF corpus.

    Args:
        rulebook_path: Path to `.json`/`.yaml`/`.yml` rulebook, dict, or `Rulebook`.
        ledger_db: Path to read-only SQLite ledger database (`ingested_ledger.sqlite`).
        docs_path: Optional path to `documents.sqlite`, `documents_pages.json`,
                   `contract_pages.json`, or a directory containing them.
        s1_backend: System-1 backend (`"gemini_decision_2"` default, `"laya"` offline,
                    `"heuristic"`, or a `System1Backend` instance).
        env_file: Optional `.env` file providing `GEMINI_API_KEY` / `LAYA_BASE_URL`, etc.
        s1_client: Optional pre-built or mocked `System1Client` (overrides `s1_backend`).
        max_rows: Per-query row cap (default 50,000; configurable per rule via `max_rows`).
        query_timeout_s: Per-rule SQLite progress-handler deadline in seconds (default 15.0).
        max_cost_usd: Optional global System-1 USD budget cap across all semantic rules.
        dry_run: If True, execute SQL & citation verification + cost estimation with 0 S1 API calls.
        s1_cache_db: Optional path to a SQLite cache for System-1 rulebook scoring results.

    Returns:
        `AuditReport` with verified citations, exact math, 3-bucket triage counts,
        System-1 cost accounting, failed_rules_count, and an auditable SHA-256 receipt hash.
    """
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rulebook = load_rulebook(rulebook_path)
    ledger_path = Path(ledger_db)
    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger SQLite database not found: {ledger_path}")

    ledger_sha256 = _sha256_file(ledger_path)
    corpus = DocumentCorpus.load(docs_path)
    conn = open_readonly_sqlite(ledger_path, timeout_s=query_timeout_s)

    active_rules = [r for r in rulebook.rules if r.enabled]
    needs_s1 = any(r.check_type == "s1_semantic_filter" for r in active_rules)
    client: System1Client | None = None
    if not dry_run and (needs_s1 or s1_client is not None):
        client = _build_s1_client(s1_backend, env_file=env_file, s1_client=s1_client)
    elif s1_client is not None:
        client = s1_client

    resolved_backend_name = (
        client.backend.name
        if client is not None
        else (s1_backend.name if isinstance(s1_backend, System1Backend) else str(s1_backend))
    )

    s1_cache: _S1ResultCache | None = _S1ResultCache(s1_cache_db) if s1_cache_db else None

    all_findings: list[AuditFinding] = []
    rule_summaries: list[RuleRunSummary] = []
    total_records_scanned = 0
    total_clean = 0
    verified_citations = 0
    unverified_citations = 0
    cumulative_s1_cost = 0.0

    try:
        for rule in active_rules:
            rt0 = time.perf_counter()
            verified_cit = corpus.verify_citation(rule.contract_citation, default_doc=rulebook.contract_doc)
            if verified_cit.verified and verified_cit.verification_status == "verified":
                verified_citations += 1
            else:
                unverified_citations += 1

            r_findings: list[AuditFinding] = []
            r_scanned = 0
            r_clean = 0
            r_s1_scored = 0
            r_s1_tokens = 0
            r_s1_cost = 0.0
            r_error: str | None = None

            rule_timeout = _safe_float(rule.params.get("query_timeout_s"), float(query_timeout_s))
            set_readonly_authorizer(conn, allowed_tables=None)
            set_query_deadline(conn, rule_timeout)

            try:
                if rule.check_type == "sql_assertion":
                    r_findings, r_scanned, r_clean = _execute_sql_assertion(
                        conn, rule, verified_cit, default_max_rows=max_rows
                    )
                elif rule.check_type == "duplicate_detector":
                    r_findings, r_scanned, r_clean = _execute_duplicate_detector(
                        conn, rule, verified_cit, default_max_rows=max_rows
                    )
                elif rule.check_type == "s1_semantic_filter":
                    (
                        r_findings,
                        r_scanned,
                        r_clean,
                        r_s1_scored,
                        r_s1_tokens,
                        r_s1_cost,
                    ) = _execute_s1_semantic_filter(
                        conn,
                        rule,
                        verified_cit,
                        client,
                        default_max_rows=max_rows,
                        dry_run=dry_run,
                        max_cost_usd=max_cost_usd,
                        cumulative_cost_usd=cumulative_s1_cost,
                        s1_cache=s1_cache,
                        backend_label=resolved_backend_name,
                    )
                    cumulative_s1_cost += r_s1_cost
                elif rule.check_type == "cross_table_deadline":
                    r_findings, r_scanned, r_clean = _execute_cross_table_deadline(
                        conn, rule, verified_cit, default_max_rows=max_rows
                    )
                else:
                    raise ValueError(f"Unsupported check_type: {rule.check_type!r}")
            except Exception as exc:
                r_error = f"{type(exc).__name__}: {exc}"
            finally:
                set_readonly_authorizer(conn, allowed_tables=None)

            rt_ms = (time.perf_counter() - rt0) * 1000.0
            hc = [f for f in r_findings if f.bucket == BUCKET_HIGH_CONFIDENCE]
            nr = [f for f in r_findings if f.bucket == BUCKET_NEEDS_REVIEW]
            hc_exp = round(sum(f.overcharge_usd for f in hc), 2)
            nr_exp = round(sum(f.overcharge_usd for f in nr), 2)

            rule_summaries.append(
                RuleRunSummary(
                    rule_id=rule.rule_id,
                    title=rule.title,
                    category=rule.category,
                    severity=rule.severity,
                    check_type=rule.check_type,
                    rows_scanned=r_scanned,
                    high_confidence_count=len(hc),
                    needs_review_count=len(nr),
                    clean_count=r_clean,
                    high_confidence_exposure_usd=hc_exp,
                    needs_review_exposure_usd=nr_exp,
                    citation_verified=verified_cit.verified,
                    citation_status=verified_cit.verification_status,
                    citation_warning=verified_cit.warning,
                    runtime_ms=rt_ms,
                    s1_items_scored=r_s1_scored,
                    s1_input_tokens=r_s1_tokens,
                    s1_cost_usd=r_s1_cost,
                    error=r_error,
                )
            )
            all_findings.extend(r_findings)
            total_records_scanned += r_scanned
            total_clean += r_clean
    finally:
        conn.close()
        if s1_cache is not None:
            s1_cache.close()

    # Sort findings deterministically: HIGH_CONFIDENCE first, then severity, then exposure desc
    sev_rank = {"high": 0, "medium": 1, "low": 2}
    bucket_rank = {BUCKET_HIGH_CONFIDENCE: 0, BUCKET_NEEDS_REVIEW: 1}
    all_findings.sort(
        key=lambda f: (
            bucket_rank.get(f.bucket, 9),
            sev_rank.get(f.severity, 9),
            -f.overcharge_usd,
            f.rule_id,
            f.record_id,
        )
    )
    for idx, f in enumerate(all_findings, start=1):
        f.finding_id = f"F-{idx:04d}"

    hc_all = [f for f in all_findings if f.bucket == BUCKET_HIGH_CONFIDENCE]
    nr_all = [f for f in all_findings if f.bucket == BUCKET_NEEDS_REVIEW]
    total_hc_exp = round(sum(f.overcharge_usd for f in hc_all), 2)
    total_nr_exp = round(sum(f.overcharge_usd for f in nr_all), 2)
    total_flagged_exp = round(total_hc_exp + total_nr_exp, 2)
    failed_rules_count = sum(1 for rs in rule_summaries if rs.error is not None)

    s1_calls = client.stats.calls if (client is not None and not dry_run) else 0
    s1_items_scored = sum(rs.s1_items_scored for rs in rule_summaries)
    s1_input_tokens = sum(rs.s1_input_tokens for rs in rule_summaries)
    s1_cost = round(sum(rs.s1_cost_usd for rs in rule_summaries), 6)

    totals_block = {
        "total_high_confidence_exposure_usd": total_hc_exp,
        "total_needs_review_exposure_usd": total_nr_exp,
        "total_flagged_exposure_usd": total_flagged_exp,
        "high_confidence_count": len(hc_all),
        "needs_review_count": len(nr_all),
        "clean_count": total_clean,
        "verified_citations_count": verified_citations,
        "unverified_citations_count": unverified_citations,
        "failed_rules_count": failed_rules_count,
    }
    receipt_sha256 = _compute_receipt_sha256(
        rulebook=rulebook,
        s1_backend=resolved_backend_name,
        records_scanned=total_records_scanned,
        totals=totals_block,
        rule_summaries=rule_summaries,
        findings=all_findings,
        ledger_sha256=ledger_sha256,
    )
    audit_id = f"{rulebook.rulebook_id}_{receipt_sha256[:12]}"
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    return AuditReport(
        audit_id=audit_id,
        rulebook_id=rulebook.rulebook_id,
        domain=rulebook.domain,
        title=rulebook.title,
        description=rulebook.description,
        ledger_db=str(ledger_path),
        docs_path=str(docs_path) if docs_path else None,
        s1_backend=resolved_backend_name,
        started_at=started_at,
        runtime_ms=runtime_ms,
        records_scanned=total_records_scanned,
        total_high_confidence_exposure_usd=total_hc_exp,
        total_needs_review_exposure_usd=total_nr_exp,
        total_flagged_exposure_usd=total_flagged_exp,
        high_confidence_count=len(hc_all),
        needs_review_count=len(nr_all),
        clean_count=total_clean,
        verified_citations_count=verified_citations,
        unverified_citations_count=unverified_citations,
        failed_rules_count=failed_rules_count,
        s1_calls=s1_calls,
        s1_items_scored=s1_items_scored,
        s1_input_tokens=s1_input_tokens,
        s1_estimated_cost_usd=s1_cost,
        receipt_sha256=receipt_sha256,
        rule_summaries=rule_summaries,
        findings=all_findings,
    )
