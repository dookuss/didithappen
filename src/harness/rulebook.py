"""Declarative Rulebook Audit Engine (100% Domain-General).

Works on ANY SQLite ledger + indexed PDF/document corpus (construction GMP,
CRE lease/CAM, municipal procurement, dealership expenses, vendor AP, etc.).

Zero required third-party dependencies (Python stdlib JSON + optional PyYAML
with a built-in minimal YAML loader fallback).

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
import time
from typing import Any, Sequence

from .system1 import System1Backend, System1Client

try:
    import yaml as _pyyaml  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional dependency
    _pyyaml = None


# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

BUCKET_HIGH_CONFIDENCE = "HIGH_CONFIDENCE"
BUCKET_NEEDS_REVIEW = "NEEDS_REVIEW"
BUCKET_CLEAN = "CLEAN"

VALID_SEVERITIES = ("high", "medium", "low")
VALID_CHECK_TYPES = (
    "sql_assertion",
    "duplicate_detector",
    "s1_semantic_filter",
    "cross_table_deadline",
)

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
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc": self.doc,
            "pages": list(self.pages),
            "clause_ref": self.clause_ref,
            "verbatim_quote": self.verbatim_quote,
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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Rulebook":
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
            "unverified_citations_count": self.unverified_citations_count,
            "s1_calls": self.s1_calls,
            "s1_items_scored": self.s1_items_scored,
            "s1_input_tokens": self.s1_input_tokens,
            "s1_estimated_cost_usd": round(self.s1_estimated_cost_usd, 6),
            "receipt_sha256": self.receipt_sha256,
            "rule_summaries": [r.to_dict() for r in self.rule_summaries],
            "findings": [f.to_dict() for f in self.findings],
        }


# ---------------------------------------------------------------------------
# Zero-Dependency JSON / YAML Rulebook Loader
# ---------------------------------------------------------------------------


def _parse_yaml_scalar(val: str) -> Any:
    s = val.strip()
    if s == "" or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            try:
                return json.loads(s)
            except Exception:
                return s[1:-1]
        return s[1:-1].replace("''", "'")
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except Exception:
            if s.startswith("[") and s.endswith("]"):
                inner = s[1:-1].strip()
                if not inner:
                    return []
                return [_parse_yaml_scalar(p) for p in inner.split(",")]
            return s
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?", s):
        return float(s)
    return s


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _minimal_yaml_load(text: str) -> Any:
    """Minimal indentation-based YAML subset parser (stdlib fallback if PyYAML missing)."""
    raw_lines = text.splitlines()
    tokens: list[tuple[int, str]] = []
    idx = 0
    while idx < len(raw_lines):
        raw = raw_lines[idx]
        stripped_no_comment = _strip_yaml_comment(raw)
        if not stripped_no_comment.strip():
            idx += 1
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        content = stripped_no_comment.lstrip(" ")
        # Handle literal/folded block scalar `|` or `>` on key: |
        if re.search(r":\s*[|>][-+]?\s*$", content):
            key_part, indicator = content.rsplit(":", 1)
            fold = indicator.strip().startswith(">")
            block_lines: list[str] = []
            idx += 1
            block_indent: int | None = None
            while idx < len(raw_lines):
                nxt = raw_lines[idx]
                if not nxt.strip():
                    block_lines.append("")
                    idx += 1
                    continue
                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if nxt_indent <= indent:
                    break
                if block_indent is None:
                    block_indent = nxt_indent
                block_lines.append(nxt[min(block_indent, nxt_indent) :])
                idx += 1
            joined = (" ".join(ln.strip() for ln in block_lines if ln.strip()) if fold else "\n".join(block_lines).rstrip())
            tokens.append((indent, f"{key_part.strip()}: {json.dumps(joined)}"))
            continue
        tokens.append((indent, content))
        idx += 1

    if not tokens:
        return {}

    def parse_block(pos: int, base_indent: int) -> tuple[Any, int]:
        if pos >= len(tokens):
            return None, pos
        first_indent, first_text = tokens[pos]
        if first_text.startswith("- ") or first_text == "-":
            arr: list[Any] = []
            while pos < len(tokens):
                ind, txt = tokens[pos]
                if ind < base_indent:
                    break
                if ind > base_indent or not (txt.startswith("- ") or txt == "-"):
                    break
                rest = txt[2:].strip() if txt.startswith("- ") else ""
                pos += 1
                if not rest:
                    if pos < len(tokens) and tokens[pos][0] > ind:
                        val, pos = parse_block(pos, tokens[pos][0])
                        arr.append(val)
                    else:
                        arr.append(None)
                elif ":" in rest and not (rest.startswith('"') or rest.startswith("'") or rest.startswith("{") or rest.startswith("[")):
                    k, v_str = rest.split(":", 1)
                    item_dict: dict[str, Any] = {}
                    v_str = v_str.strip()
                    if v_str:
                        item_dict[k.strip()] = _parse_yaml_scalar(v_str)
                    elif pos < len(tokens) and tokens[pos][0] > ind + 2:
                        item_dict[k.strip()], pos = parse_block(pos, tokens[pos][0])
                    else:
                        item_dict[k.strip()] = None
                    if pos < len(tokens) and tokens[pos][0] > ind:
                        sub, pos = parse_block(pos, tokens[pos][0])
                        if isinstance(sub, dict):
                            item_dict.update(sub)
                    arr.append(item_dict)
                else:
                    arr.append(_parse_yaml_scalar(rest))
            return arr, pos

        obj: dict[str, Any] = {}
        while pos < len(tokens):
            ind, txt = tokens[pos]
            if ind < base_indent:
                break
            if ind > base_indent:
                break
            if txt.startswith("- ") or txt == "-":
                break
            if ":" not in txt:
                pos += 1
                continue
            k, v_str = txt.split(":", 1)
            key = k.strip().strip('"').strip("'")
            v_str = v_str.strip()
            pos += 1
            if v_str:
                obj[key] = _parse_yaml_scalar(v_str)
            elif pos < len(tokens) and tokens[pos][0] > ind:
                val, pos = parse_block(pos, tokens[pos][0])
                obj[key] = val
            else:
                obj[key] = None
        return obj, pos

    result, _ = parse_block(0, tokens[0][0])
    return result


def parse_rulebook_text(text: str, suffix: str = ".json") -> dict[str, Any]:
    """Parse rulebook JSON or YAML text with zero mandatory third-party deps."""
    suf = suffix.lower()
    stripped = text.lstrip()
    if suf == ".json" or stripped.startswith("{"):
        data = json.loads(text)
    elif _pyyaml is not None:
        data = _pyyaml.safe_load(text)
    else:
        data = _minimal_yaml_load(text)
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
    """Verify every non-empty ellipsis-separated segment of `quote` exists in order in `text`."""
    norm_q = _normalize_match_text(quote).lower()
    norm_t = _normalize_match_text(text).lower()
    if not norm_q or not norm_t:
        return False
    segments = [seg.strip() for seg in re.split(r"\.\.\.|…", norm_q) if len(seg.strip()) >= 3]
    if not segments:
        return norm_q in norm_t
    cursor = 0
    for seg in segments:
        pos = norm_t.find(seg, cursor)
        if pos < 0:
            return False
        cursor = pos + len(seg)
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
                    cols = {c["name"] for c in conn.execute(f"PRAGMA table_info({_qident(doc_tbl)})")}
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
                cols = {c["name"] for c in conn.execute(f"PRAGMA table_info({_qident(tbl)})")}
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

    def verify_citation(self, citation: ContractCitation, default_doc: str | None = None) -> VerifiedCitation:
        """Dynamically verify a rule citation against indexed PDF pages.

        Guarantees zero hallucinated citations silently pass as verified.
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

        # Page numbers verified, no quote/clause supplied
        snippet = _extract_verbatim_snippet(pages_map[existing_pages[0]], "")
        return VerifiedCitation(
            doc=resolved_doc,
            pages=list(citation.pages),
            clause_ref=citation.clause_ref,
            claimed_quote="",
            verified=True,
            verification_status="verified",
            verified_quote=snippet,
            verified_pages=existing_pages,
            warning=None,
        )


# ---------------------------------------------------------------------------
# SQLite Read-Only & Utility Helpers
# ---------------------------------------------------------------------------


def _open_readonly_sqlite(db_path: str | Path) -> sqlite3.Connection:
    p = str(Path(db_path).resolve())
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        conn = sqlite3.connect(f"file:{p}?mode=ro&immutable=1", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn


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
    return [str(r["name"]) for r in conn.execute(f"PRAGMA table_info({_qident(table)})").fetchall()]


_RE_SQL_MUTATING = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|PRAGMA|REINDEX)\b",
    re.IGNORECASE,
)


def _strip_sql_comments_and_literals(sql: str) -> str:
    # Remove -- comments, /* */ comments, and single-quoted literals for safety scanning
    s = re.sub(r"--[^\n]*", " ", sql)
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.DOTALL)
    s = re.sub(r"'(?:''|[^'])*'", "''", s)
    return s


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


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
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


def _parse_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s:
        return None
    # Fast ISO path: YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS...
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for fmt in ("%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y", "%d-%b-%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s[:20], fmt).date()
        except ValueError:
            continue
    return None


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
# Environment File & System-1 Factory Helpers
# ---------------------------------------------------------------------------


def _parse_env_file(env_file: str | Path | None) -> dict[str, str]:
    if not env_file:
        return {}
    p = Path(env_file)
    if not p.exists():
        raise FileNotFoundError(f"Environment file not found: {p}")
    env_vals: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        env_vals[k] = v
    return env_vals


def _build_s1_client(
    s1_backend: str | System1Backend,
    env_file: str | Path | None = None,
    s1_client: System1Client | None = None,
) -> System1Client:
    if s1_client is not None:
        return s1_client
    if isinstance(s1_backend, System1Backend):
        return System1Client(backend=s1_backend)

    env_map = _parse_env_file(env_file)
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
    if bname == "jev":
        base_url = _get("JEV_BASE_URL")
        api_key = _get("JEV_API_KEY")
        return System1Client(backend="jev", base_url=base_url, api_key=api_key)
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
    cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({_qident(cluster_table)})").fetchall()}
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
) -> tuple[list[AuditFinding], int, int]:
    p = rule.params
    sql = _validate_readonly_select(str(p.get("sql") or p.get("query") or ""))
    sql_params = p.get("sql_params")
    source_table = str(p.get("source_table") or p.get("table") or "").strip()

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
        rows = conn.execute(sql, sql_params).fetchall()
    elif isinstance(sql_params, (list, tuple)):
        rows = conn.execute(sql, tuple(sql_params)).fetchall()
    else:
        rows = conn.execute(sql).fetchall()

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

        rec_id = str(
            d.get("record_id")
            or d.get("id")
            or raw_record.get("record_id")
            or raw_record.get("id")
            or f"{rule.rule_id}_row_{idx}"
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
        conf = float(d.get("confidence", 1.0))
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
    if vendor_col and vendor_col not in col_set:
        raise ValueError(f"duplicate_detector rule {rule.rule_id!r}: vendor_col {vendor_col!r} not in {table!r}.")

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

    where_frag = _validate_where_fragment(p.get("where_sql"))
    where_clause = f" WHERE {where_frag}" if where_frag else ""
    sql = f"SELECT rowid AS _rowid, * FROM {_qident(table)}{where_clause}"
    raw_rows = [_row_to_jsonable_dict(r) for r in conn.execute(sql).fetchall()]
    rows_scanned = len(raw_rows)

    # Prepare normalized record representations
    records: list[dict[str, Any]] = []
    for r in raw_rows:
        amt = _safe_float(r.get(amount_col), 0.0)
        if abs(amt) < min_amount:
            continue
        raw_vendor = str(r.get(vendor_col) or "").strip() if vendor_col else ""
        cluster_key = cluster_map.get(raw_vendor.lower()) if raw_vendor else None
        norm_vendor = cluster_key if cluster_key else normalize_vendor_name(raw_vendor)
        inv_raw = str(r.get(invoice_col) or "").strip() if invoice_col and invoice_col in col_set else ""
        desc_raw = str(r.get(desc_col) or "").strip() if desc_col and desc_col in col_set else ""
        dt = _parse_date(r.get(date_col)) if date_col and date_col in col_set else None
        rec_id = str(r.get(id_col) if id_col and r.get(id_col) is not None else r.get("_rowid"))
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
                if date_window is not None and cand["date"] and orig["date"]:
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
            overcharge = round(abs(cand["amount"]), 2)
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
    s1_client: System1Client,
) -> tuple[list[AuditFinding], int, int, int, int, float]:
    p = rule.params
    candidate_sql = p.get("candidate_sql") or p.get("sql")
    table = str(p.get("table") or p.get("source_table") or "").strip()

    if candidate_sql:
        sql = _validate_readonly_select(str(candidate_sql))
        rows = [_row_to_jsonable_dict(r) for r in conn.execute(sql).fetchall()]
        if table:
            _get_table_columns(conn, table)
            total_scanned = int(conn.execute(f"SELECT COUNT(*) FROM {_qident(table)}").fetchone()[0])
        elif p.get("count_sql"):
            total_scanned = int(conn.execute(_validate_readonly_select(str(p["count_sql"]))).fetchone()[0])
        else:
            total_scanned = len(rows)
    elif table:
        _get_table_columns(conn, table)
        where_frag = _validate_where_fragment(p.get("where_sql"))
        where_clause = f" WHERE {where_frag}" if where_frag else ""
        total_scanned = int(conn.execute(f"SELECT COUNT(*) FROM {_qident(table)}").fetchone()[0])
        rows = [
            _row_to_jsonable_dict(r)
            for r in conn.execute(f"SELECT rowid AS _rowid, * FROM {_qident(table)}{where_clause}").fetchall()
        ]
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

    tokens_before = s1_client.stats.input_tokens
    scored_before = s1_client.stats.items_scored

    backend_name = getattr(s1_client.backend, "name", "unknown")
    model_name = getattr(s1_client.backend, "model", backend_name)

    probs_and_meta: list[tuple[float, dict[str, Any]]] = []
    if s1_mode == "choice":
        choices = p.get("choices")
        question = str(p.get("question") or p.get("s1_question") or p.get("statement") or rule.title)
        flag_choices_raw = p.get("flag_choices") or p.get("positive_choices") or []
        flag_choices = {str(c) for c in flag_choices_raw}
        if not choices:
            raise ValueError(f"s1_semantic_filter choice rule {rule.rule_id!r} requires 'choices'.")
        results = s1_client.classify_batch(items, choices=choices, question=question, batch_size=batch_size)
        for res in results:
            if flag_choices:
                if res.probabilities:
                    prob = min(1.0, sum(float(res.probabilities.get(fc, 0.0)) for fc in flag_choices))
                else:
                    prob = res.answer_confidence if res.choice in flag_choices else 0.0
            else:
                prob = res.answer_confidence
            probs_and_meta.append(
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
        statement = str(p.get("statement") or p.get("s1_statement") or p.get("question") or rule.title)
        results_noul = s1_client.noul_batch(items, statement=statement, batch_size=batch_size)
        for res in results_noul:
            probs_and_meta.append(
                (
                    round(float(res.probability), 4),
                    {
                        "mode": "noul",
                        "confidence": round(float(res.confidence), 4),
                    },
                )
            )

    delta_tokens = max(0, s1_client.stats.input_tokens - tokens_before)
    delta_scored = max(0, s1_client.stats.items_scored - scored_before)
    rule_cost = _estimate_s1_cost_usd(backend_name, delta_tokens)
    per_item_tokens = int(round(delta_tokens / max(1, len(rows))))
    per_item_cost = round(rule_cost / max(1, len(rows)), 6)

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

        rec_id = str(
            (r.get(id_col) if id_col else None)
            or r.get("record_id")
            or r.get("id")
            or r.get("_rowid")
            or f"{rule.rule_id}_cand_{idx}"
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
) -> tuple[list[AuditFinding], int, int]:
    p = rule.params
    left_table = str(p.get("left_table") or "").strip()
    right_table = str(p.get("right_table") or "").strip()
    left_join_col = str(p.get("left_join_col") or "").strip()
    right_join_col = str(p.get("right_join_col") or "").strip()
    left_date_col = str(p.get("left_date_col") or "").strip()
    right_date_col = str(p.get("right_date_col") or "").strip()
    max_days = float(p.get("max_days", 0))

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

    left_where = _validate_where_fragment(p.get("left_where_sql"))
    right_where = _validate_where_fragment(p.get("right_where_sql"))

    l_sql = f"SELECT rowid AS _rowid, * FROM {_qident(left_table)}" + (f" WHERE {left_where}" if left_where else "")
    r_sql = f"SELECT rowid AS _rowid, * FROM {_qident(right_table)}" + (f" WHERE {right_where}" if right_where else "")

    left_rows = [_row_to_jsonable_dict(r) for r in conn.execute(l_sql).fetchall()]
    right_rows = [_row_to_jsonable_dict(r) for r in conn.execute(r_sql).fetchall()]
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
    for lr in left_rows:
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
        rec_id = str(lr.get(id_col) if id_col and lr.get(id_col) is not None else lr.get("_rowid"))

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
                formula = (
                    f"{left_table}.{left_date_col} ({ldt.isoformat()}) - "
                    f"{right_table}.{right_date_col} ({rdt.isoformat()}) = {lag_days} days > "
                    f"max_days ({max_days:g}) [{over_by:g} days late, ref={jkey}]; exposure = {exp_calc}"
                )
                summary = (
                    f"{rec_id} (ref {jkey}): {lag_days}-day lag ({rdt.isoformat()} -> {ldt.isoformat()}) "
                    f"exceeds {max_days:g}-day deadline by {over_by:g} days; exposure ${overcharge:,.2f}."
                )
                raw_snap = {k: v for k, v in lr.items() if k != "_rowid"}
                raw_snap["_joined_right_record"] = {k: v for k, v in rr.items() if k != "_rowid"}
                raw_snap["_deadline_lag_days"] = lag_days
                raw_snap["_deadline_max_days"] = max_days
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

    clean_count = max(0, rows_scanned - len(findings))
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
) -> str:
    canonical = {
        "rulebook_id": rulebook.rulebook_id,
        "domain": rulebook.domain,
        "title": rulebook.title,
        "s1_backend": s1_backend,
        "records_scanned": records_scanned,
        "totals": totals,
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
) -> AuditReport:
    """Execute a declarative rulebook deterministically over a SQLite ledger + PDF corpus.

    Args:
        rulebook_path: Path to `.json`/`.yaml`/`.yml` rulebook, dict, or `Rulebook`.
        ledger_db: Path to read-only SQLite ledger database (`ingested_ledger.sqlite`).
        docs_path: Optional path to `documents.sqlite`, `documents_pages.json`,
                   `contract_pages.json`, or a directory containing them.
        s1_backend: System-1 backend (`"gemini_decision_2"` default, `"laya"` offline,
                    `"jev"`, `"heuristic"`, or a `System1Backend` instance).
        env_file: Optional `.env` file providing `GEMINI_API_KEY` / `LAYA_BASE_URL`, etc.
        s1_client: Optional pre-built or mocked `System1Client` (overrides `s1_backend`).

    Returns:
        `AuditReport` with verified citations, exact math, 3-bucket triage counts,
        System-1 cost accounting, and an auditable SHA-256 receipt hash.
    """
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    rulebook = load_rulebook(rulebook_path)
    ledger_path = Path(ledger_db)
    if not ledger_path.exists():
        raise FileNotFoundError(f"Ledger SQLite database not found: {ledger_path}")

    corpus = DocumentCorpus.load(docs_path)
    conn = _open_readonly_sqlite(ledger_path)

    active_rules = [r for r in rulebook.rules if r.enabled]
    needs_s1 = any(r.check_type == "s1_semantic_filter" for r in active_rules)
    client: System1Client | None = None
    if needs_s1 or s1_client is not None:
        client = _build_s1_client(s1_backend, env_file=env_file, s1_client=s1_client)

    resolved_backend_name = (
        client.backend.name
        if client is not None
        else (s1_backend.name if isinstance(s1_backend, System1Backend) else str(s1_backend))
    )

    all_findings: list[AuditFinding] = []
    rule_summaries: list[RuleRunSummary] = []
    total_records_scanned = 0
    total_clean = 0
    unverified_citations = 0

    try:
        for rule in active_rules:
            rt0 = time.perf_counter()
            verified_cit = corpus.verify_citation(rule.contract_citation, default_doc=rulebook.contract_doc)
            if not verified_cit.verified:
                unverified_citations += 1

            r_findings: list[AuditFinding] = []
            r_scanned = 0
            r_clean = 0
            r_s1_scored = 0
            r_s1_tokens = 0
            r_s1_cost = 0.0
            r_error: str | None = None

            try:
                if rule.check_type == "sql_assertion":
                    r_findings, r_scanned, r_clean = _execute_sql_assertion(conn, rule, verified_cit)
                elif rule.check_type == "duplicate_detector":
                    r_findings, r_scanned, r_clean = _execute_duplicate_detector(conn, rule, verified_cit)
                elif rule.check_type == "s1_semantic_filter":
                    assert client is not None
                    (
                        r_findings,
                        r_scanned,
                        r_clean,
                        r_s1_scored,
                        r_s1_tokens,
                        r_s1_cost,
                    ) = _execute_s1_semantic_filter(conn, rule, verified_cit, client)
                elif rule.check_type == "cross_table_deadline":
                    r_findings, r_scanned, r_clean = _execute_cross_table_deadline(conn, rule, verified_cit)
                else:
                    raise ValueError(f"Unsupported check_type: {rule.check_type!r}")
            except Exception as exc:
                r_error = f"{type(exc).__name__}: {exc}"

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

    s1_calls = client.stats.calls if client is not None else 0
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
        "unverified_citations_count": unverified_citations,
    }
    receipt_sha256 = _compute_receipt_sha256(
        rulebook=rulebook,
        s1_backend=resolved_backend_name,
        records_scanned=total_records_scanned,
        totals=totals_block,
        rule_summaries=rule_summaries,
        findings=all_findings,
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
        unverified_citations_count=unverified_citations,
        s1_calls=s1_calls,
        s1_items_scored=s1_items_scored,
        s1_input_tokens=s1_input_tokens,
        s1_estimated_cost_usd=s1_cost,
        receipt_sha256=receipt_sha256,
        rule_summaries=rule_summaries,
        findings=all_findings,
    )
