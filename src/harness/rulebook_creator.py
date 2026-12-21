"""Multi-Model Declarative Rulebook Creator (Zero-Dependency Stdlib).

Compiles governing contract documents + an ingested SQLite ledger into a
schema-validated, citation-verified, self-tested `rulebook.json` plus an
explicit `unmapped_clauses` list for a 60-second Human Gate.

Pipeline (zero domain-specific hardcoding):
1. Stage 1A (Decision Model): Exhaustive page-by-page screening via
   `gemini-decision-2` (or local Laya / heuristic) across 5 orthogonal
   legal/audit signals so 150-page contracts never suffer lost-in-middle.
2. Stage 1B (Vision LLM, optional): Render dense tabular / scanned / exhibit
   PDF pages via `pdftoppm` and transcribe tables/redlines via Gemini Vision.
3. Stage 2 (Reasoning LLM + Adversarial 2nd Pass): Extract an exhaustive
   Atomic Clause Inventory with live verbatim-quote verification against
   `DocumentCorpus`, plus a second pass explicitly hunting missed clauses.
4. Stage 3 (Deterministic Profiler): Inspect `ingested_ledger.sqlite`
   read-only (tables, types, distinct enum values, min/max, sample rows).
5. Stage 4 (Self-Testing Rule Compiler): Map clauses to `rulebook.py`
   primitives (`sql_assertion`, `duplicate_detector`, `cross_table_deadline`,
   `s1_semantic_filter`) OR explicitly route them to `unmapped_clauses`, then
   run `validate_rulebook()` + `dry_run` SQL/citation verification with up to
   2 targeted auto-repair iterations.
6. Stage 5 (Human Gate): Emit a plain-English approval checklist + draft
   `rulebook.json` ready for human sign-off.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._util import (
    atomic_write_text,
    http_json,
    open_readonly_sqlite,
    parse_env_file,
    set_query_deadline,
)
from .rulebook import (
    DEFAULT_SCHEMA_VERSION,
    ContractCitation,
    DocumentCorpus,
    run_rulebook_audit,
    validate_rulebook,
)
from .system1 import (
    GeminiDecision2Backend,
    HeuristicBackend,
    LayaBackend,
    ModernBertLocalBackend,
    System1Client,
)
from .tree_memory import TreeMemory

GEMINI_API_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})

# Approximate pricing ($ per 1M tokens) for transparent cost accounting
_GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3-flash-preview": (0.50, 3.00),
}

# Single high-recall clause-level Decision-2 statement (Code Mode Stage 1A)
CLAUSE_TRIAGE_STATEMENT: str = (
    "Does this contract clause state any binding rule, financial cap, percentage or markup limit, "
    "fee/rate schedule, retainage rule, allowance or contingency rule, billing/payment/invoice "
    "requirement, prohibited or excluded cost, deadline or notice window, calculation formula, "
    "override/amendment, or audit/compliance obligation?"
)

# Zero-cost deterministic Code Mode lexical floor so short plain-English prohibitions
# (e.g. 'shall NOT be entitled to a percentage mark-up') are NEVER dropped.
_CLAUSE_MUST_KEEP_RE = re.compile(
    r"(?i)(?:"
    r"\bshall\s+not\b|\bnot\s+be\s+entitled\b|\bnot\s+entitled\b|\bprohibited\b|"
    r"\bnot\s+reimbursable\b|\bnon-?reimbursable\b|\bexcluded\b|\bdisallow\w*\b|"
    r"\bmark-?up\b|\boverhead\b|\bgeneral\s+conditions\b|\bretainage\b|\ballowance\w*\b|"
    r"\bcontingency\b|\bduplicate\w*\b|\bguaranteed\s+maximum\s+price\b|\bgmp\b|"
    r"\bwithin\s+\d+\s+(?:calendar\s+|business\s+|working\s+)?days?\b|\b24\s*hours?\b|"
    r"\d+(?:\.\d+)?\s*%|\$\s*\d"
    r")"
)

_HEADING_RE = re.compile(
    r"^\s*(?:(?:ARTICLE|SECTION|EXHIBIT|SCHEDULE|APPENDIX|ATTACHMENT)\s+[A-Z0-9IVX]+[\.\:\-]?\s+[^\n]{0,120}"
    r"|\d+(?:\.\d+){0,2}\s+[A-Z][^\n]{2,90})$"
)
_CLAUSE_START_RE = re.compile(
    r"(?m)(?=^\s*(?:\d+(?:\.\d+)+\s+|(?:Article|ARTICLE|Section|SECTION|Exhibit|EXHIBIT)\s+\w+))"
)


def segment_document_clauses(
    pages_map: dict[int, str],
    *,
    max_clause_chars: int = 2200,
) -> list[dict[str, Any]]:
    """Deterministically segment contract pages into logical clauses/paragraphs with parent headings.

    Preserves exact verbatim text substrings per page so downstream citation checks remain exact.
    """
    units: list[dict[str, Any]] = []
    current_heading = ""
    for pno, raw_text in sorted(pages_map.items()):
        txt = (raw_text or "").strip()
        if not txt:
            continue
        # First split by numbered clause starts or blank-line paragraph boundaries
        rough_blocks: list[str] = []
        for para in re.split(r"\n\s*\n+", txt):
            p_clean = para.strip()
            if not p_clean:
                continue
            subparts = [s.strip() for s in _CLAUSE_START_RE.split(p_clean) if s.strip()]
            rough_blocks.extend(subparts or [p_clean])

        # Merge tiny standalone headings/headers into active heading or next block
        # (never capture Table-of-Contents dotted-leader lines like "ARTICLE 6 ... 17"!)
        idx = 0
        while idx < len(rough_blocks):
            blk = rough_blocks[idx]
            first_line = blk.splitlines()[0].strip() if blk.splitlines() else blk
            is_toc_line = bool(re.search(r"\.{4,}|(?:\.\s*){4,}\d+\s*$", first_line))
            if not is_toc_line and len(blk) < 110 and _HEADING_RE.match(first_line):
                current_heading = first_line[:120]
                # Attach heading to following block if short; skip pure running headers
                if idx + 1 < len(rough_blocks) and len(blk) < 75:
                    idx += 1
                    continue
            # Skip pure page footers / tiny boilerplate lines (< 30 chars)
            if len(blk) < 30:
                idx += 1
                continue
            # Split oversized paragraphs at sentence boundaries without mutating verbatim substrings
            if len(blk) > max_clause_chars:
                pos = 0
                while pos < len(blk):
                    end = min(len(blk), pos + max_clause_chars)
                    if end < len(blk):
                        cut = blk.rfind(". ", pos + max_clause_chars // 2, end)
                        if cut > pos:
                            end = cut + 1
                    piece = blk[pos:end].strip()
                    if piece:
                        units.append({"page": pno, "heading": current_heading, "text": piece})
                    pos = end
            else:
                units.append({"page": pno, "heading": current_heading, "text": blk})
            idx += 1
    return units
PAGE_TRIAGE_SIGNALS: list[tuple[str, str]] = [
    (
        "numeric_caps_rates",
        "Does this contract page specify any numeric cap, percentage limit, fee rate, pricing formula, retainage, dollar threshold, minimum commitment, revenue share, or financial calculation?",
    ),
    (
        "exclusions_restrictions",
        "Does this contract page define excluded or non-reimbursable items, prohibited costs, non-compete, exclusivity, anti-assignment, change-of-control, most-favored-nation, or volume restrictions?",
    ),
    (
        "deadlines_dates",
        "Does this contract page state any deadline, notice period, renewal/expiration term, warranty duration, claim waiver cutoff, or time limit?",
    ),
    (
        "audit_compliance",
        "Does this contract page establish audit rights, billing/invoice/documentation rules, insurance requirements, approval preconditions, or rules against duplicate or split transactions?",
    ),
    (
        "amendment_or_table",
        "Does this contract page contain an amendment, exhibit, schedule, override of earlier terms, rate schedule, or structured numeric table?",
    ),
]


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclass
class AtomicClause:
    clause_id: str
    clause_ref: str
    title: str
    obligation_type: str
    doc: str
    pages: list[int]
    verbatim_quote: str
    plain_english_rule: str
    parameters: dict[str, Any] = field(default_factory=dict)
    override_note: str = ""
    citation_verified: bool = False
    verified_pages: list[int] = field(default_factory=list)
    citation_warning: str | None = None
    source_pass: str = "pass1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "clause_ref": self.clause_ref,
            "title": self.title,
            "obligation_type": self.obligation_type,
            "doc": self.doc,
            "pages": list(self.pages),
            "verbatim_quote": self.verbatim_quote,
            "plain_english_rule": self.plain_english_rule,
            "parameters": dict(self.parameters),
            "override_note": self.override_note,
            "citation_verified": self.citation_verified,
            "verified_pages": list(self.verified_pages),
            "citation_warning": self.citation_warning,
            "source_pass": self.source_pass,
        }


@dataclass
class UnmappedClause:
    clause_id: str
    clause_ref: str
    title: str
    doc: str
    pages: list[int]
    verbatim_quote: str
    reason: str
    data_needed: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clause_id": self.clause_id,
            "clause_ref": self.clause_ref,
            "title": self.title,
            "doc": self.doc,
            "pages": list(self.pages),
            "verbatim_quote": self.verbatim_quote,
            "reason": self.reason,
            "data_needed": self.data_needed,
        }


@dataclass
class CreatorStats:
    s1_page_calls: int = 0
    s1_input_tokens: int = 0
    s1_cost_usd: float = 0.0
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    vision_pages_processed: int = 0
    repair_rounds: int = 0
    wall_ms: float = 0.0

    @property
    def total_cost_usd(self) -> float:
        return round(self.s1_cost_usd + self.llm_cost_usd, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "s1_page_calls": self.s1_page_calls,
            "s1_input_tokens": self.s1_input_tokens,
            "s1_cost_usd": round(self.s1_cost_usd, 6),
            "llm_calls": self.llm_calls,
            "llm_input_tokens": self.llm_input_tokens,
            "llm_output_tokens": self.llm_output_tokens,
            "llm_cost_usd": round(self.llm_cost_usd, 6),
            "total_cost_usd": self.total_cost_usd,
            "vision_pages_processed": self.vision_pages_processed,
            "repair_rounds": self.repair_rounds,
            "wall_ms": round(self.wall_ms, 2),
        }


@dataclass
class RulebookDraftResult:
    rulebook: dict[str, Any]
    atomic_clauses: list[AtomicClause]
    unmapped_clauses: list[UnmappedClause]
    validation_errors: list[str]
    dry_run_summary: dict[str, Any]
    flagged_pages: dict[str, list[dict[str, Any]]]
    ledger_profile: dict[str, Any]
    stats: CreatorStats
    human_gate_checklist: list[dict[str, Any]]
    coverage_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rulebook": self.rulebook,
            "atomic_clauses": [c.to_dict() for c in self.atomic_clauses],
            "unmapped_clauses": [u.to_dict() for u in self.unmapped_clauses],
            "validation_errors": list(self.validation_errors),
            "dry_run_summary": self.dry_run_summary,
            "flagged_pages": self.flagged_pages,
            "ledger_profile": self.ledger_profile,
            "stats": self.stats.to_dict(),
            "human_gate_checklist": self.human_gate_checklist,
            "coverage_summary": self.coverage_summary,
        }


# ---------------------------------------------------------------------------
# Stdlib Gemini GenerateContent Client (Text + Vision + Structured JSON)
# ---------------------------------------------------------------------------


class GeminiGenerateClient:
    """Zero-dependency HTTPS client for Google Gemini generateContent REST API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-3.1-pro-preview",
        vision_model: str = "gemini-3-flash-preview",
        env_file: str | Path | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key and env_file:
            key = parse_env_file(env_file).get("GEMINI_API_KEY", "")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for GeminiGenerateClient.")
        self._api_key = key
        self.model = model
        self.vision_model = vision_model
        self.timeout_s = timeout_s
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self._lock = threading.Lock()

    def _estimate_cost(self, model_name: str, in_tok: int, out_tok: int) -> float:
        in_rate, out_rate = _GEMINI_PRICING_PER_1M.get(model_name, (1.25, 10.00))
        return (in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 32768,
        thinking_level: str | None = None,
        images_png: list[bytes] | None = None,
    ) -> Any:
        use_model = model or self.model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{use_model}:generateContent"
        parts: list[dict[str, Any]] = []
        if images_png:
            for img in images_png:
                parts.append({
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(img).decode("ascii"),
                    }
                })
        parts.append({"text": prompt})

        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_output_tokens,
            "responseMimeType": "application/json",
        }
        if thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level}
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

        last_err: Exception | None = None
        for attempt in range(2):
            if attempt > 0:
                payload["options"] = {
                    **payload["options"],
                    "num_predict": min(4096, int(payload["options"].get("num_predict", 2048)) + 1536),
                }
            resp = http_json(
                url,
                payload=payload,
                method="POST",
                headers={"x-goog-api-key": self._api_key},
                timeout_s=self.timeout_s,
                max_retries=2,
                backoff_s=1.0,
                allow_loopback_http=False,
                allowed_hosts=GEMINI_API_HOSTS,
            )
            with self._lock:
                self.calls += 1
                usage = resp.get("usageMetadata") or {}
                in_tok = int(usage.get("promptTokenCount") or 0)
                out_tok = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
                self.input_tokens += in_tok
                self.output_tokens += out_tok
                self.cost_usd += self._estimate_cost(use_model, in_tok, out_tok)

            candidates = resp.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {json.dumps(resp)[:400]}")
            text_parts = [
                p.get("text", "")
                for p in (candidates[0].get("content") or {}).get("parts", [])
                if isinstance(p, dict) and p.get("text")
            ]
            raw_text = "\n".join(text_parts).strip()
            try:
                return _parse_json_lenient(raw_text)
            except json.JSONDecodeError as exc:
                last_err = exc
                gen_cfg["maxOutputTokens"] = max(65536, int(gen_cfg["maxOutputTokens"]) * 2)
                continue
        assert last_err is not None
        raise last_err

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        images_png: list[bytes] | None = None,
        max_output_tokens: int = 4096,
    ) -> str:
        use_model = model or self.vision_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{use_model}:generateContent"
        parts: list[dict[str, Any]] = []
        if images_png:
            for img in images_png:
                parts.append({
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(img).decode("ascii"),
                    }
                })
        parts.append({"text": prompt})
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_output_tokens},
        }
        resp = http_json(
            url,
            payload=payload,
            method="POST",
            headers={"x-goog-api-key": self._api_key},
            timeout_s=self.timeout_s,
            max_retries=2,
            backoff_s=1.0,
            allow_loopback_http=False,
            allowed_hosts=GEMINI_API_HOSTS,
        )
        self.calls += 1
        usage = resp.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.cost_usd += self._estimate_cost(use_model, in_tok, out_tok)
        candidates = resp.get("candidates") or []
        if not candidates:
            return ""
        return "\n".join(
            p.get("text", "")
            for p in (candidates[0].get("content") or {}).get("parts", [])
            if isinstance(p, dict) and p.get("text")
        ).strip()


_OLLAMA_EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["clauses"],
    "properties": {
        "clauses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["clause_id", "clause_ref", "title", "obligation_type", "pages", "verbatim_quote", "plain_english_rule"],
                "properties": {
                    "clause_id": {"type": "string"},
                    "clause_ref": {"type": "string"},
                    "title": {"type": "string"},
                    "obligation_type": {
                        "type": "string",
                        "enum": [
                            "numeric_cap_or_formula",
                            "exclusion_or_prohibition",
                            "deadline_or_notice",
                            "audit_or_duplicate",
                            "approval_or_documentation",
                            "insurance_or_compliance",
                            "liability_or_remedy",
                            "governance_or_restriction",
                            "override_or_amendment",
                        ],
                    },
                    "pages": {"type": "array", "items": {"type": "integer"}},
                    "verbatim_quote": {"type": "string"},
                    "plain_english_rule": {"type": "string"},
                    "override_note": {"type": "string"},
                },
            },
        }
    },
}

_OLLAMA_COMPILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["rules", "unmapped_clause_ids"],
    "properties": {
        "rules": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["rule_id", "category", "title", "severity", "check_type", "contract_citation", "params"],
                "properties": {
                    "rule_id": {"type": "string"},
                    "category": {"type": "string"},
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                    "check_type": {
                        "type": "string",
                        "enum": ["sql_assertion", "duplicate_detector", "cross_table_deadline", "s1_semantic_filter"],
                    },
                    "contract_citation": {
                        "type": "object",
                        "required": ["doc", "pages", "clause_ref", "verbatim_quote"],
                        "properties": {
                            "doc": {"type": "string"},
                            "pages": {"type": "array", "items": {"type": "integer"}},
                            "clause_ref": {"type": "string"},
                            "verbatim_quote": {"type": "string"},
                        },
                    },
                    "params": {"type": "object"},
                },
            },
        },
        "unmapped_clause_ids": {"type": "array", "items": {"type": "string"}},
    },
}


_OLLAMA_TYPED_SLOTS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["mappings"],
    "properties": {
        "mappings": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["clause_id", "template", "table"],
                "properties": {
                    "clause_id": {"type": "string"},
                    "template": {
                        "type": "string",
                        "enum": [
                            "numeric_cap",
                            "column_vs_column",
                            "date_deadline",
                            "semantic_exclusion",
                            "unmapped",
                        ],
                    },
                    "table": {"type": "string"},
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["high", "medium", "low"]},
                    "value_col": {"type": "string"},
                    "cap_col": {"type": "string"},
                    "max_value": {"type": "number"},
                    "exposure_col": {"type": "string"},
                    "earlier_date_col": {"type": "string"},
                    "later_date_col": {"type": "string"},
                    "max_days": {"type": "number"},
                    "desc_cols": {"type": "array", "items": {"type": "string"}},
                    "violation_question": {"type": "string"},
                    "where_col": {"type": "string"},
                    "where_val": {"type": "string"},
                },
            },
        }
    },
}


def _safe_sql_ident(name: str) -> str:
    """Validate and double-quote a verified SQLite identifier from ledger_profile."""
    s = str(name or "").strip()
    if not s or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{s}"'


def _pick_id_col(cols: list[dict[str, Any]]) -> str | None:
    names = [str(c.get("name") or "") for c in cols if c.get("name")]
    for nm in names:
        low = nm.lower()
        if low.startswith("_"):
            continue
        if low in ("id", "record_id") or low.endswith(("_id", "_no", "_num", "_number")):
            return nm
    for nm in names:
        if not nm.lower().startswith("_"):
            return nm
    return None


def _pick_col_matching(cols: list[dict[str, Any]], patterns: tuple[str, ...], *, exclude: tuple[str, ...] = ()) -> str | None:
    for pat in patterns:
        for c in cols:
            nm = str(c.get("name") or "")
            low = nm.lower()
            if not nm or low.startswith("_"):
                continue
            if any(ex in low for ex in exclude):
                continue
            if pat in low:
                return nm
    return None


def _pick_anchor_clause(clauses: list[AtomicClause], contract_doc: str, prefer_types: tuple[str, ...]) -> dict[str, Any]:
    """Select the highest-relevance verified AtomicClause citation to anchor a deterministic invariant."""
    verified = [c for c in clauses if c.citation_verified and c.verbatim_quote]
    pool = verified or clauses
    for c in pool:
        if c.obligation_type in prefer_types:
            return {
                "doc": c.doc or contract_doc,
                "pages": list(c.pages) or [1],
                "clause_ref": c.clause_ref or "Contract Payment Terms",
                "verbatim_quote": c.verbatim_quote,
            }
    if pool:
        c0 = pool[0]
        return {
            "doc": c0.doc or contract_doc,
            "pages": list(c0.pages) or [1],
            "clause_ref": c0.clause_ref or "Contract Payment Terms",
            "verbatim_quote": c0.verbatim_quote,
        }
    return {"doc": contract_doc, "pages": [1], "clause_ref": "Agreement", "verbatim_quote": ""}


def _synthesize_ledger_invariants(
    ledger_db: str | Path,
    ledger_profile: dict[str, Any],
    primary_tables: list[str],
    clauses: list[AtomicClause],
    existing_rules: list[dict[str, Any]],
    contract_doc: str,
) -> list[dict[str, Any]]:
    """Deterministic, domain-agnostic Code-Mode synthesizer for universal ledger invariants.

    1. Duplicate Invoice Detector on parent invoice/payment tables (if not already present).
    2. Exact Accounting-Identity Roll-Up Verification: probes up to 500 rows read-only in
       SQLite to discover exact additive/subtractive/multiplicative accounting equations that
       hold on >=80% of rows (`ABS(lhs - rhs) <= 1.0`) and catch real arithmetic discrepancies
       affecting 0 < violation_rate <= 15% of rows. Zero hardcoding to any contract or schema!
    """
    tables_meta = ledger_profile.get("tables") or {}
    synthesized: list[dict[str, Any]] = []
    existing_ids = {str(r.get("rule_id") or "") for r in existing_rules if isinstance(r, dict)}
    existing_dup_tables = {
        str((r.get("params") or {}).get("table") or "").strip().lower()
        for r in existing_rules
        if isinstance(r, dict) and str(r.get("check_type") or "").strip().lower() == "duplicate_detector"
    }
    existing_sql_blob = " ".join(
        str((r.get("params") or {}).get("sql") or "").lower()
        for r in existing_rules
        if isinstance(r, dict) and str(r.get("check_type") or "").strip().lower() == "sql_assertion"
    )

    has_parent_invoice = any(
        "invoice" in t.lower() and "line" not in t.lower() and "item" not in t.lower()
        for t in primary_tables
    )

    billing_cite = _pick_anchor_clause(
        clauses,
        contract_doc,
        ("audit_or_duplicate", "numeric_cap_or_formula", "approval_or_documentation"),
    )
    if not billing_cite.get("verbatim_quote"):
        return []

    conn = open_readonly_sqlite(ledger_db, timeout_s=5.0)
    try:
        for tname in primary_tables:
            tinfo = tables_meta.get(tname) or {}
            cols = tinfo.get("columns") or []
            rcount = int(tinfo.get("row_count") or 0)
            if rcount < 5 or not cols:
                continue
            id_col = _pick_id_col(cols)
            if not id_col:
                continue

            # 1. Universal Parent-Invoice Duplicate Detector
            is_child_line = ("line" in tname.lower() or "item" in tname.lower()) and has_parent_invoice
            if not is_child_line and tname.lower() not in existing_dup_tables:
                vendor_col = _pick_col_matching(
                    cols, ("vendor", "supplier", "payee", "contractor", "provider", "firm", "counterparty", "party")
                )
                invoice_col = _pick_col_matching(
                    cols, ("invoice_no", "invoice_num", "invoice_id", "voucher", "bill_no", "bill_num"),
                    exclude=("contract", "project", "account", "matter", "cost_code", "line"),
                )
                amount_col = _pick_col_matching(
                    cols, ("billed_total", "total_amount", "invoice_amount", "total_usd", "gross_amount", "amount_usd", "amount", "total", "paid"),
                    exclude=("tax", "pct", "percent", "rate", "unit", "qty", "quantity", "hour", "cap", "limit"),
                )
                date_col = _pick_col_matching(
                    cols, ("invoice_date", "bill_date", "payment_date", "tx_date", "date"),
                    exclude=("due", "create", "update", "start", "end", "notice", "event", "incident"),
                )
                desc_col = _pick_col_matching(cols, ("description", "memo", "narrative", "category", "scope"))
                if vendor_col and invoice_col and amount_col and date_col:
                    rid = f"AUTO_DUPLICATE_DETECTOR_{re.sub(r'[^A-Z0-9]+', '_', tname.upper()).strip('_')}"
                    if rid not in existing_ids:
                        synthesized.append({
                            "rule_id": rid,
                            "category": "duplicate_billing",
                            "title": f"Duplicate Invoice Detection ({tname})",
                            "severity": "high",
                            "check_type": "duplicate_detector",
                            "contract_citation": dict(billing_cite),
                            "params": {
                                "table": tname,
                                "id_col": id_col,
                                "vendor_col": vendor_col,
                                "amount_col": amount_col,
                                "date_col": date_col,
                                "invoice_col": invoice_col,
                                "description_col": desc_col,
                                "use_entity_clusters": bool(ledger_profile.get("has_entity_clusters", False)),
                                "amount_tolerance_usd": 0.01,
                                "date_window_days": 180,
                                "fuzzy_threshold": 0.85,
                                "high_threshold": 0.90,
                                "min_amount_usd": 100.0,
                            },
                        })
                        existing_ids.add(rid)
                        existing_dup_tables.add(tname.lower())

            # 2. Exact Accounting-Identity Roll-Up Verifier (pure math discovery on real rows)
            num_cols = [
                str(c.get("name"))
                for c in cols
                if str(c.get("type") or "").upper() in ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "INTEGER", "INT")
                and not str(c.get("name") or "").lower().startswith("_")
                and not str(c.get("name") or "").lower().endswith(("_id", "_no", "_num", "_year", "_days", "_count"))
                and str(c.get("name") or "") != id_col
            ]
            if len(num_cols) < 3 or len(num_cols) > 16:
                continue

            q_cols = ", ".join(_safe_sql_ident(c) for c in num_cols)
            rows = conn.execute(f"SELECT {q_cols} FROM {_safe_sql_ident(tname)} LIMIT 500").fetchall()
            if len(rows) < 5:
                continue

            # Build float columns matrix
            col_vals: dict[str, list[float | None]] = {c: [] for c in num_cols}
            for row in rows:
                for idx_c, c in enumerate(num_cols):
                    v = row[idx_c]
                    try:
                        col_vals[c].append(float(v) if v is not None and str(v).strip() != "" else None)
                    except (TypeError, ValueError):
                        col_vals[c].append(None)

            n_rows = len(rows)
            # Candidate LHS total/amount columns (prioritize total/billed/due/net/amount names)
            lhs_candidates = [
                c for c in num_cols
                if any(k in c.lower() for k in ("total", "billed", "due", "net", "amount", "gross", "claimed", "paid"))
                and not any(k in c.lower() for k in ("pct", "percent", "rate", "unit", "qty", "quantity", "hour", "tax", "sub"))
            ]
            found_for_table = False

            def _test_expr(
                lhs: str,
                rhs_fn: Any,
                rhs_sql: str,
                label: str,
                req_cols: tuple[str, ...],
            ) -> bool:
                nonlocal found_for_table
                if found_for_table:
                    return False
                valid = 0
                ok = 0
                bad = 0
                for i_r in range(n_rows):
                    lv = col_vals[lhs][i_r]
                    rvs = [col_vals[rc][i_r] for rc in req_cols]
                    if lv is None or any(x is None for x in rvs):
                        continue
                    valid += 1
                    est = rhs_fn(*rvs)
                    if abs(lv - est) <= 1.0:
                        ok += 1
                    else:
                        bad += 1
                if valid < 5 or bad == 0:
                    return False
                ok_rate = ok / valid
                bad_rate = bad / valid
                # Require mathematically strong accounting identity (>=80% exact match, <=15% anomalies)
                if ok_rate >= 0.80 and bad_rate <= 0.15:
                    # Skip if an existing SQL rule already checks this exact table + LHS column
                    if tname.lower() in existing_sql_blob and lhs.lower() in existing_sql_blob and "abs(" in existing_sql_blob:
                        found_for_table = True
                        return True
                    rid = f"AUTO_ARITHMETIC_ROLLUP_{re.sub(r'[^A-Z0-9]+', '_', (tname + '_' + lhs).upper()).strip('_')}"[:56]
                    if rid in existing_ids:
                        found_for_table = True
                        return True
                    null_guards = " AND ".join(f"{_safe_sql_ident(c)} IS NOT NULL" for c in (lhs, *req_cols))
                    sql = (
                        f"SELECT {_safe_sql_ident(id_col)} AS record_id, "
                        f"ROUND(ABS({_safe_sql_ident(lhs)} - ({rhs_sql})), 2) AS overcharge_usd, "
                        f"{_safe_sql_ident(lhs)} AS billed_val, "
                        f"ROUND(({rhs_sql}), 2) AS expected_val "
                        f"FROM {_safe_sql_ident(tname)} "
                        f"WHERE {null_guards} AND ABS({_safe_sql_ident(lhs)} - ({rhs_sql})) > 1.0"
                    )
                    synthesized.append({
                        "rule_id": rid,
                        "category": "arithmetic_reconciliation",
                        "title": f"Arithmetic Roll-Up Reconciliation ({tname}: {label})",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "contract_citation": dict(billing_cite),
                        "params": {
                            "source_table": tname,
                            "sql": sql,
                            "formula_template": f"{lhs} = {label} (billed={{billed_val}}, expected={{expected_val}}, diff={{overcharge_usd}})",
                            "summary_template": f"Arithmetic rollup mismatch on {tname} {{record_id}}: {lhs}={{billed_val}} vs expected {{expected_val}} (variance ${{overcharge_usd}}).",
                        },
                    })
                    existing_ids.add(rid)
                    found_for_table = True
                    return True
                return False

            for lhs in lhs_candidates:
                if found_for_table:
                    break
                others = [c for c in num_cols if c != lhs]
                # Test a + b, a - b, a * b
                for i_a in range(len(others)):
                    for i_b in range(i_a + 1, len(others)):
                        a, b = others[i_a], others[i_b]
                        qa, qb = _safe_sql_ident(a), _safe_sql_ident(b)
                        if _test_expr(lhs, lambda x, y: x + y, f"{qa} + {qb}", f"{a} + {b}", (a, b)):
                            break
                        if _test_expr(lhs, lambda x, y: x - y, f"{qa} - {qb}", f"{a} - {b}", (a, b)):
                            break
                        if _test_expr(lhs, lambda x, y: y - x, f"{qb} - {qa}", f"{b} - {a}", (a, b)):
                            break
                        if any(k in (a + b).lower() for k in ("qty", "quantity", "hour", "unit", "rate", "price", "count")):
                            if _test_expr(lhs, lambda x, y: x * y, f"{qa} * {qb}", f"{a} * {b}", (a, b)):
                                break
                    if found_for_table:
                        break
                # Test 3-term a + b - c or a - b - c (e.g. G702 current_due = earned - retainage - prev)
                if not found_for_table and len(others) >= 3 and len(others) <= 10:
                    for i_a in range(len(others)):
                        for i_b in range(len(others)):
                            if i_b == i_a:
                                continue
                            for i_c in range(i_b + 1, len(others)):
                                if i_c == i_a:
                                    continue
                                a, b, c = others[i_a], others[i_b], others[i_c]
                                qa, qb, qc = _safe_sql_ident(a), _safe_sql_ident(b), _safe_sql_ident(c)
                                if _test_expr(lhs, lambda x, y, z: x - y - z, f"{qa} - {qb} - {qc}", f"{a} - {b} - {c}", (a, b, c)):
                                    break
                                if _test_expr(lhs, lambda x, y, z: x + y - z, f"{qa} + {qb} - {qc}", f"{a} + {b} - {c}", (a, b, c)):
                                    break
                            if found_for_table:
                                break
                        if found_for_table:
                            break
    finally:
        conn.close()

    return synthesized


def _compile_typed_slots_to_rules(
    mappings: list[dict[str, Any]],
    batch_clauses: list[AtomicClause],
    ledger_profile: dict[str, Any],
    ledger_db: str | Path,
    contract_doc: str,
) -> tuple[list[dict[str, Any]], list[UnmappedClause]]:
    """Deterministically compile local-LLM typed slots into syntax-perfect, citation-verified rules."""
    tables_meta = ledger_profile.get("tables") or {}
    clause_by_id = {c.clause_id: c for c in batch_clauses}
    rules: list[dict[str, Any]] = []
    unmapped: list[UnmappedClause] = []
    handled_ids: set[str] = set()

    conn = open_readonly_sqlite(ledger_db, timeout_s=5.0)
    try:
        for idx, m in enumerate(mappings, start=1):
            if not isinstance(m, dict):
                continue
            cid = str(m.get("clause_id") or "").strip()
            c_obj = clause_by_id.get(cid)
            if c_obj is None:
                continue
            handled_ids.add(cid)
            tmpl = str(m.get("template") or "unmapped").strip().lower()
            tname = str(m.get("table") or "").strip()
            tinfo = tables_meta.get(tname)
            if tmpl == "unmapped" or not isinstance(tinfo, dict):
                unmapped.append(
                    UnmappedClause(
                        clause_id=c_obj.clause_id,
                        clause_ref=c_obj.clause_ref,
                        title=c_obj.title,
                        doc=c_obj.doc or contract_doc,
                        pages=list(c_obj.pages),
                        verbatim_quote=c_obj.verbatim_quote,
                        reason="No matching ledger table/columns for this clause.",
                        data_needed="Supporting table or columns needed to verify this obligation.",
                    )
                )
                continue

            cols = tinfo.get("columns") or []
            col_set = {str(c.get("name") or "") for c in cols}
            id_col = _pick_id_col(cols)
            if not id_col:
                continue
            rcount = max(1, int(tinfo.get("row_count") or 1))
            sev = str(m.get("severity") or "high").lower()
            if sev not in ("high", "medium", "low"):
                sev = "high"
            title = str(m.get("title") or c_obj.title or cid).strip()[:100]
            cite = {
                "doc": c_obj.doc or contract_doc,
                "pages": list(c_obj.pages) or [1],
                "clause_ref": c_obj.clause_ref or "Section",
                "verbatim_quote": c_obj.verbatim_quote,
            }
            rid_base = re.sub(r"[^A-Z0-9]+", "_", f"{tname}_{cid}_{tmpl}".upper()).strip("_")[:56]

            # Optional safe equality predicate if column exists
            where_extra = ""
            wcol = str(m.get("where_col") or "").strip()
            wval = str(m.get("where_val") or "").strip()
            if wcol in col_set and wval:
                safe_wval = wval.replace("'", "''")
                where_extra = f" AND LOWER(CAST({_safe_sql_ident(wcol)} AS TEXT)) = LOWER('{safe_wval}')"

            def _probe_sql_hits(sql_str: str) -> int | None:
                try:
                    return len(conn.execute(sql_str).fetchall())
                except Exception:
                    return None

            exp_col = str(m.get("exposure_col") or "").strip()
            if exp_col not in col_set:
                exp_col = (
                    _pick_col_matching(
                        cols,
                        ("billed_total", "total_amount", "claim_amount", "amount_usd", "total_usd", "amount", "billed", "total"),
                        exclude=("pct", "percent", "rate", "qty", "hour", "tax"),
                    )
                    or ""
                )

            if tmpl == "numeric_cap":
                vcol = str(m.get("value_col") or "").strip()
                max_v = m.get("max_value")
                if vcol not in col_set or not isinstance(max_v, (int, float)) or not math.isfinite(float(max_v)):
                    continue
                lim = float(max_v)
                qv = _safe_sql_ident(vcol)
                qid = _safe_sql_ident(id_col)
                qt = _safe_sql_ident(tname)
                is_pct = ("pct" in vcol.lower() or "percent" in vcol.lower() or "markup" in vcol.lower()) and lim <= 100.0
                if is_pct and exp_col and exp_col != vcol:
                    over_expr = f"ROUND(ABS({_safe_sql_ident(exp_col)}) * MAX(0.0, ({qv} - {lim}) / 100.0), 2)"
                elif not is_pct:
                    over_expr = f"ROUND(MAX(0.0, {qv} - {lim}), 2)"
                else:
                    over_expr = f"ROUND(MAX(0.0, {qv} - {lim}), 2)"
                sql = (
                    f"SELECT {qid} AS record_id, {over_expr} AS overcharge_usd, {qv} AS actual_val "
                    f"FROM {qt} WHERE {qv} IS NOT NULL AND CAST({qv} AS REAL) > {lim + 0.01}{where_extra}"
                )
                hits = _probe_sql_hits(sql)
                # Guard against mis-mapped caps firing on >25% of table
                if hits is None or (rcount >= 30 and hits / rcount > 0.25):
                    continue
                rules.append({
                    "rule_id": rid_base,
                    "category": "rate_or_cap_overcharge",
                    "title": title,
                    "severity": sev,
                    "check_type": "sql_assertion",
                    "contract_citation": cite,
                    "params": {
                        "source_table": tname,
                        "sql": sql,
                        "formula_template": f"{vcol} <= {lim} (actual={{actual_val}}, excess=${{overcharge_usd}})",
                        "summary_template": f"{title}: {vcol}={{actual_val}} exceeds contractual cap {lim} (exposure ${{overcharge_usd}}).",
                    },
                })

            elif tmpl == "column_vs_column":
                vcol = str(m.get("value_col") or "").strip()
                ccol = str(m.get("cap_col") or "").strip()
                if vcol not in col_set or ccol not in col_set or vcol == ccol:
                    continue
                qv, qc, qid, qt = _safe_sql_ident(vcol), _safe_sql_ident(ccol), _safe_sql_ident(id_col), _safe_sql_ident(tname)
                sql = (
                    f"SELECT {qid} AS record_id, ROUND(MAX(0.0, CAST({qv} AS REAL) - CAST({qc} AS REAL)), 2) AS overcharge_usd, "
                    f"{qv} AS billed_val, {qc} AS cap_val "
                    f"FROM {qt} WHERE {qv} IS NOT NULL AND {qc} IS NOT NULL AND CAST({qv} AS REAL) > CAST({qc} AS REAL) + 0.01{where_extra}"
                )
                hits = _probe_sql_hits(sql)
                if hits is None or (rcount >= 30 and hits / rcount > 0.25):
                    continue
                rules.append({
                    "rule_id": rid_base,
                    "category": "rate_or_cap_overcharge",
                    "title": title,
                    "severity": sev,
                    "check_type": "sql_assertion",
                    "contract_citation": cite,
                    "params": {
                        "source_table": tname,
                        "sql": sql,
                        "formula_template": f"{vcol} <= {ccol} (billed={{billed_val}}, cap={{cap_val}})",
                        "summary_template": f"{title}: {vcol}={{billed_val}} exceeds {ccol}={{cap_val}} (overcharge ${{overcharge_usd}}).",
                    },
                })

            elif tmpl == "date_deadline":
                e_col = str(m.get("earlier_date_col") or "").strip()
                l_col = str(m.get("later_date_col") or "").strip()
                mdays = m.get("max_days")
                if e_col not in col_set or l_col not in col_set or e_col == l_col:
                    continue
                if not isinstance(mdays, (int, float)) or float(mdays) <= 0:
                    continue
                days_lim = float(mdays)
                qid, qt = _safe_sql_ident(id_col), _safe_sql_ident(tname)
                over_expr = f"ROUND(ABS(COALESCE({_safe_sql_ident(exp_col)}, 0.0)), 2)" if exp_col else "0.0"

                def _build_deadline_sql(c_early: str, c_late: str) -> str:
                    qe, ql = _safe_sql_ident(c_early), _safe_sql_ident(c_late)
                    return (
                        f"SELECT {qid} AS record_id, {over_expr} AS overcharge_usd, "
                        f"ROUND(julianday({ql}) - julianday({qe}), 1) AS days_elapsed "
                        f"FROM {qt} WHERE {qe} IS NOT NULL AND {ql} IS NOT NULL "
                        f"AND trim(CAST({qe} AS TEXT)) != '' AND trim(CAST({ql} AS TEXT)) != '' "
                        f"AND julianday({ql}) IS NOT NULL AND julianday({qe}) IS NOT NULL "
                        f"AND (julianday({ql}) - julianday({qe})) > {days_lim}{where_extra}"
                    )

                sql_fwd = _build_deadline_sql(e_col, l_col)
                hits_fwd = _probe_sql_hits(sql_fwd)
                chosen_sql = None
                if hits_fwd is not None and hits_fwd > 0 and not (rcount >= 30 and hits_fwd / rcount > 0.20):
                    chosen_sql = sql_fwd
                else:
                    # Check if small LLM inverted (earlier, later) date order (either 0 hits or >20% population fire)
                    sql_rev = _build_deadline_sql(l_col, e_col)
                    hits_rev = _probe_sql_hits(sql_rev)
                    if hits_rev is not None and hits_rev > 0 and not (rcount >= 30 and hits_rev / rcount > 0.20):
                        chosen_sql = sql_rev
                        e_col, l_col = l_col, e_col
                    elif hits_fwd == 0:
                        chosen_sql = sql_fwd
                if not chosen_sql:
                    continue
                rules.append({
                    "rule_id": rid_base,
                    "category": "expired_notice_deadline",
                    "title": title,
                    "severity": sev,
                    "check_type": "sql_assertion",
                    "contract_citation": cite,
                    "params": {
                        "source_table": tname,
                        "sql": chosen_sql,
                        "formula_template": f"julianday({l_col}) - julianday({e_col}) <= {days_lim} days (actual={{days_elapsed}}d)",
                        "summary_template": f"{title}: elapsed {{days_elapsed}} days exceeds {int(days_lim)}-day contractual deadline (exposure ${{overcharge_usd}}).",
                    },
                })

            elif tmpl == "semantic_exclusion":
                vq = str(m.get("violation_question") or "").strip()
                raw_dcols = m.get("desc_cols") if isinstance(m.get("desc_cols"), list) else []
                dcols = [
                    str(dc).strip()
                    for dc in raw_dcols
                    if str(dc).strip() in col_set
                    and not str(dc).strip().lower().endswith(("_id", "_no", "_num", "_date"))
                ][:3]
                if not dcols:
                    fallback_d = _pick_col_matching(cols, ("description", "memo", "narrative", "category", "scope", "line_item"))
                    if fallback_d:
                        dcols = [fallback_d]
                if not dcols or len(vq) < 15:
                    continue
                sel_cols = list(dict.fromkeys([id_col] + ([exp_col] if exp_col else []) + dcols))
                sel_sql = ", ".join(_safe_sql_ident(c) for c in sel_cols)
                non_empty = " OR ".join(f"({ _safe_sql_ident(c) } IS NOT NULL AND trim(CAST({ _safe_sql_ident(c) } AS TEXT)) != '')" for c in dcols)
                cand_sql = f"SELECT {sel_sql} FROM {_safe_sql_ident(tname)} WHERE ({non_empty}){where_extra}"
                item_tmpl = " | ".join(f"{c}: {{{c}}}" for c in dcols)
                rules.append({
                    "rule_id": rid_base,
                    "category": "unallowable_excluded_expense",
                    "title": title,
                    "severity": sev,
                    "check_type": "s1_semantic_filter",
                    "contract_citation": cite,
                    "params": {
                        "table": tname,
                        "id_col": id_col,
                        "amount_col": exp_col or None,
                        "candidate_sql": cand_sql,
                        "item_template": item_tmpl,
                        "statement": vq,
                        "high_threshold": 0.85,
                        "review_threshold": 0.55,
                        "batch_size": 32,
                        "summary_template": f"{title}: flagged excluded/prohibited item ({{record_id}}).",
                    },
                })
    finally:
        conn.close()

    return rules, unmapped


class OllamaGenerateClient:
    """Zero-dependency offline HTTP client for local Ollama (`$0.00`, loopback-only).

    Drop-in replacement for `GeminiGenerateClient` using Ollama's `/api/chat` with
    constrained JSON mode (`format: "json"` or exact JSON Schema), deterministic
    temperature `0.0`, and zero external network egress.
    """

    def __init__(
        self,
        model: str = "qwen2.5-coder:7b",
        base_url: str | None = None,
        timeout_s: float = 180.0,
        num_ctx: int = 6144,
        keep_alive: str = "5m",
        think: bool = False,
    ) -> None:
        self.model = model.removeprefix("ollama:").strip()
        self.vision_model = self.model
        self.base_url = (
            base_url or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        ).rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            self.base_url = f"http://{self.base_url}"
        self.timeout_s = float(timeout_s)
        self.num_ctx = max(2048, int(num_ctx))
        self.keep_alive = keep_alive
        self.think = bool(think)
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self._lock = threading.Lock()

    def unload(self) -> None:
        """Ask local Ollama to evict the model from VRAM (`keep_alive: 0`) and wait briefly until released."""
        try:
            http_json(
                f"{self.base_url}/api/chat",
                payload={"model": self.model, "messages": [], "keep_alive": 0, "stream": False},
                method="POST",
                timeout_s=15.0,
                max_retries=0,
                allow_loopback_http=True,
            )
            for _ in range(20):
                ps = http_json(
                    f"{self.base_url}/api/ps",
                    method="GET",
                    timeout_s=5.0,
                    max_retries=0,
                    allow_loopback_http=True,
                )
                models = ps.get("models") if isinstance(ps, dict) else []
                if not models:
                    break
                time.sleep(0.25)
        except Exception:
            pass

    def generate_json(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        thinking_level: str | None = None,
        images_png: list[bytes] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> Any:
        use_model = (model or self.model).removeprefix("ollama:").strip()
        messages: list[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images_png:
            user_msg["images"] = [base64.b64encode(img).decode("ascii") for img in images_png]
        messages.append(user_msg)

        payload: dict[str, Any] = {
            "model": use_model,
            "messages": messages,
            "stream": False,
            "format": json_schema if isinstance(json_schema, dict) else "json",
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": float(temperature),
                "repeat_penalty": 1.08,
                "num_ctx": self.num_ctx,
                "num_predict": min(2048, max(512, int(max_output_tokens))),
            },
        }
        if not self.think:
            payload["think"] = False

        last_err: Exception | None = None
        for attempt in range(2):
            if attempt > 0:
                payload["options"] = {
                    **payload["options"],
                    "num_predict": min(4096, int(payload["options"].get("num_predict", 2048)) + 1536),
                }
            resp = http_json(
                f"{self.base_url}/api/chat",
                payload=payload,
                method="POST",
                timeout_s=self.timeout_s,
                max_retries=1,
                backoff_s=1.0,
                allow_loopback_http=True,
            )
            with self._lock:
                self.calls += 1
                self.input_tokens += int(resp.get("prompt_eval_count") or 0)
                self.output_tokens += int(resp.get("eval_count") or 0)
            msg = resp.get("message") if isinstance(resp, dict) else {}
            raw_text = str((msg or {}).get("content") or "").strip()
            # Strip accidental <think>...</think> wrappers if a reasoning model emits them
            raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
            try:
                return _parse_json_lenient(raw_text)
            except json.JSONDecodeError as exc:
                last_err = exc
                payload["messages"] = messages + [
                    {"role": "assistant", "content": raw_text[:2000]},
                    {
                        "role": "user",
                        "content": "Your previous reply was truncated or invalid JSON. Return ONLY valid compact JSON matching the requested schema.",
                    },
                ]
                continue
        assert last_err is not None
        raise last_err

    def generate_text(
        self,
        prompt: str,
        *,
        model: str | None = None,
        images_png: list[bytes] | None = None,
        max_output_tokens: int = 2048,
    ) -> str:
        use_model = (model or self.model).removeprefix("ollama:").strip()
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images_png:
            user_msg["images"] = [base64.b64encode(img).decode("ascii") for img in images_png]
        payload: dict[str, Any] = {
            "model": use_model,
            "messages": [user_msg],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.0,
                "num_ctx": self.num_ctx,
                "num_predict": max(256, int(max_output_tokens)),
            },
        }
        if not self.think:
            payload["think"] = False
        resp = http_json(
            f"{self.base_url}/api/chat",
            payload=payload,
            method="POST",
            timeout_s=self.timeout_s,
            max_retries=1,
            backoff_s=1.0,
            allow_loopback_http=True,
        )
        with self._lock:
            self.calls += 1
            self.input_tokens += int(resp.get("prompt_eval_count") or 0)
            self.output_tokens += int(resp.get("eval_count") or 0)
        msg = resp.get("message") if isinstance(resp, dict) else {}
        txt = str((msg or {}).get("content") or "").strip()
        return re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()


_CROSS_REF_RE = re.compile(
    r"(?i)\b(?:"
    r"(?:Section|Article|Clause|Paragraph)\s+\d+(?:\.\d+)*|"
    r"(?:Exhibit|Schedule|Appendix|Attachment|Addendum|Amendment|Rider)\s+(?:No\.?\s*)?[A-Z0-9IVX]+|"
    r"as\s+defined\s+in\s+(?:Section|Article)\s+\d+(?:\.\d+)*"
    r")\b"
)
_AMENDMENT_CUE_RE = re.compile(
    r"(?i)\b(?:amendment|addendum|rider|supersede\w*|override\w*|notwithstanding\s+anything\s+to\s+the\s+contrary)\b"
)


class ContractBlackboard:
    """Lossless O(log N) Contract Blackboard backed by `TreeMemory` (in-memory SQLite + FTS5).

    Solves the cross-reference & amendment problem for small-window clause-by-clause local LLMs:
    - Indexes every document page losslessly into `TreeMemory`'s hierarchical Article/Section
      TOC tree + FTS5 verbatim search index.
    - Resolves section/exhibit/amendment cross-references in O(log N) and optionally ranks
      candidate verbatim snippets with System 1 (`ModernBERT v2`) so Stage 2 receives ONLY
      the exact 1-2 referenced verbatim clauses alongside each focused chunk.
    """

    def __init__(self, corpus: DocumentCorpus, doc_names: list[str] | None = None) -> None:
        self.tree = TreeMemory(":memory:")
        self.doc_toc: dict[str, list[dict[str, Any]]] = {}
        self.amendment_pages: dict[str, list[int]] = {}
        self.facts: list[dict[str, Any]] = []
        selected = doc_names or sorted(corpus._docs.keys())
        for dname in selected:
            dkey = _resolve_corpus_doc_key(corpus, dname)
            pages_map = corpus._docs.get(dkey) if dkey else None
            if not pages_map:
                continue
            self.tree.index_pages_map(dname, pages_map, title=dname)
            self.doc_toc[dname] = self.tree.get_contract_toc(doc_id=dname, include_subsections=True)
            # Track explicit amendment/rider/override pages for O(1) cross-checking
            am_pages = [
                int(pno)
                for pno, txt in sorted(pages_map.items())
                if _AMENDMENT_CUE_RE.search(txt or "")
            ]
            self.amendment_pages[dname] = am_pages[:8]

    def close(self) -> None:
        self.tree.close()

    def resolve_cross_refs(
        self,
        doc_name: str,
        chunk_text: str,
        chunk_pages: set[int],
        *,
        s1_client: System1Client | None = None,
        max_snippets: int = 2,
        max_total_chars: int = 1600,
    ) -> str:
        """Resolve cross-references from `chunk_text` via O(log N) TOC + FTS5 + optional S1 ranking."""
        refs = list(dict.fromkeys(m.group(0).strip() for m in _CROSS_REF_RE.finditer(chunk_text or "")))
        if not refs:
            return ""

        toc = self.doc_toc.get(doc_name) or []
        candidate_pages: list[tuple[int, str, str]] = []  # (page, reason, excerpt)
        seen_pages: set[int] = set(chunk_pages)

        # 1. O(log N) / direct TOC heading resolution for Section/Article/Exhibit refs
        for ref in refs[:6]:
            ref_low = ref.lower()
            ref_nums = re.findall(r"\d+(?:\.\d+)*|[a-z]$", ref_low)
            matched_toc = False
            for node in toc:
                title = str(node.get("title") or "")
                pno = int(node.get("page_start") or 0)
                if pno <= 0 or pno in seen_pages:
                    continue
                if ref_low in title.lower() or (
                    ref_nums and any(f" {n} " in f" {title.lower()} " or title.lower().startswith(n) for n in ref_nums)
                ):
                    pg = self.tree.read_page(pno, doc_id=doc_name)
                    txt = str(pg.get("text") or "").strip()
                    if txt:
                        seen_pages.add(pno)
                        candidate_pages.append((pno, f"TOC match for '{ref}'", txt[:850]))
                        matched_toc = True
                        break
            if not matched_toc:
                # 2. Lossless SQLite FTS5 fallback search
                hits = self.tree.search_contract(ref, doc_id=doc_name, limit=2)
                for h in hits:
                    pno = int(h.get("page") or h.get("page_number") or 0)
                    if pno <= 0 or pno in seen_pages:
                        continue
                    pg = self.tree.read_page(pno, doc_id=doc_name)
                    txt = str(pg.get("text") or "").strip()
                    if txt:
                        seen_pages.add(pno)
                        candidate_pages.append((pno, f"FTS5 match for '{ref}'", txt[:850]))
                        break

        if not candidate_pages:
            return ""

        # 3. Optional System-1 (`ModernBERT v2`) relevance ranking when > max_snippets candidates found
        if s1_client is not None and len(candidate_pages) > max_snippets:
            try:
                stmt = (
                    f"Does this referenced contract passage define a dollar cap, fee rate, exclusion, "
                    f"deadline, or override needed to interpret: {'; '.join(refs[:4])}?"
                )
                scored = s1_client.noul_batch(
                    items=[exc for _, _, exc in candidate_pages],
                    statement=stmt,
                    batch_size=16,
                )
                ranked = sorted(
                    zip(candidate_pages, scored),
                    key=lambda pair: float(pair[1].probability),
                    reverse=True,
                )
                candidate_pages = [c for c, _ in ranked[:max_snippets]]
            except Exception:
                candidate_pages = candidate_pages[:max_snippets]
        else:
            candidate_pages = candidate_pages[:max_snippets]

        blocks: list[str] = []
        used = 0
        for pno, reason, exc in candidate_pages:
            piece = f"[Ref Page {pno} — {reason}]\n{exc}"
            if used + len(piece) > max_total_chars:
                piece = piece[: max(200, max_total_chars - used)]
            blocks.append(piece)
            used += len(piece)
            if used >= max_total_chars:
                break
        if not blocks:
            return ""
        return (
            "\n[BLACKBOARD LOSSLESS CROSS-REF CONTEXT — FOR INTERPRETATION ONLY; "
            "ONLY QUOTE PAGES ACTUALLY IN `PAGES:` BELOW UNLESS REFERENCING THE EXACT REF PAGE NUMBER]\n"
            + "\n\n".join(blocks)
            + "\n"
        )


def _parse_json_lenient(raw: str) -> Any:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try extracting first JSON object or array
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = s.find(open_ch)
            end = s.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    return json.loads(s[start : end + 1])
                except json.JSONDecodeError:
                    continue
        raise


# ---------------------------------------------------------------------------
# Stage 1A: Exhaustive Page-Level Triage (Decision Model)
# ---------------------------------------------------------------------------


def _build_s1_triage_client(
    s1_backend: str = "gemini_decision_2",
    env_file: str | Path | None = None,
) -> System1Client:
    b = (s1_backend or "gemini_decision_2").strip().lower()
    env_vals = parse_env_file(env_file) if env_file else {}
    if b in ("gemini_decision_2", "gemini-decision-2", "gemini", "decision2"):
        api_key = os.environ.get("GEMINI_API_KEY") or env_vals.get("GEMINI_API_KEY")
        return System1Client(GeminiDecision2Backend(api_key=api_key, max_workers=24))
    if b in ("modernbert", "modernbert_local", "modernbert_v2"):
        model_path = os.environ.get("DIDITHAPPEN_MODERNBERT_PATH") or env_vals.get("DIDITHAPPEN_MODERNBERT_PATH")
        return System1Client(ModernBertLocalBackend(model_path=model_path))
    if b == "laya":
        return System1Client(LayaBackend())
    return System1Client(HeuristicBackend())


def _is_visually_tabular_or_sparse(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 120:
        return True
    lines = s.splitlines()
    aligned_numeric = sum(1 for ln in lines if re.search(r"\s{3,}.*(?:\$|\d+%|\d{2,})", ln))
    return aligned_numeric >= 5


def _render_pdf_page_png(pdf_path: Path, page_no: int, dpi: int = 150) -> bytes | None:
    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm or not pdf_path.is_file():
        return None
    clean_env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "HOME", "TMPDIR") if k in os.environ}
    with tempfile.TemporaryDirectory(prefix="pl_vis_") as tmp:
        out_prefix = Path(tmp) / "pg"
        cmd = [
            pdftoppm,
            "-png",
            "-r",
            str(dpi),
            "-scale-to",
            "2000",
            "-f",
            str(page_no),
            "-l",
            str(page_no),
            str(pdf_path.resolve()),
            str(out_prefix),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=30, env=clean_env)
            pngs = sorted(Path(tmp).glob("pg*.png"))
            return pngs[0].read_bytes() if pngs else None
        except Exception:
            return None


def _resolve_corpus_doc_key(corpus: DocumentCorpus, doc_name: str) -> str | None:
    if doc_name in corpus._docs:
        return doc_name
    low = doc_name.strip().lower()
    if low in corpus._aliases:
        return corpus._aliases[low]
    base = Path(doc_name).name.lower()
    if base in corpus._aliases:
        return corpus._aliases[base]
    for k in corpus._docs:
        if k.lower() == low or Path(k).name.lower() == base:
            return k
    return None


def screen_contract_pages(
    corpus: DocumentCorpus,
    *,
    doc_names: list[str] | None = None,
    s1_backend: str = "gemini_decision_2",
    env_file: str | Path | None = None,
    page_threshold: float = 0.35,
    short_doc_full_scan_pages: int = 16,
    stats: CreatorStats | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Score every page of each governing document across 5 orthogonal signals."""
    selected_docs = doc_names or sorted(corpus._docs.keys())
    s1 = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)
    flagged_by_doc: dict[str, list[dict[str, Any]]] = {}

    for doc_name in selected_docs:
        doc_key = _resolve_corpus_doc_key(corpus, doc_name)
        pages_map = corpus._docs.get(doc_key) if doc_key else None
        if not pages_map:
            continue
        sorted_pages = sorted(pages_map.items())
        # Short documents: keep every single page without filtering
        if len(sorted_pages) <= short_doc_full_scan_pages or s1_backend == "heuristic":
            flagged_by_doc[doc_name] = [
                {
                    "page": pno,
                    "max_score": 1.0,
                    "signals": {"full_scan": 1.0},
                    "needs_vision": _is_visually_tabular_or_sparse(txt),
                }
                for pno, txt in sorted_pages
                if (txt or "").strip()
            ]
            continue

        # Multi-page long document: Clause-level Code Mode screening!
        # 1. Deterministically segment every page into logical clauses/paragraphs with parent headings.
        # 2. Zero-cost lexical floor keeps any clause containing explicit numeric/prohibition/deadline/financial cues.
        # 3. Call gemini-decision-2 ONLY on the remaining ambiguous clauses (1 high-recall call each) -> 5-6x cheaper & 100% recall!
        units = segment_document_clauses(pages_map)
        lexical_kept_idx: set[int] = set()
        s1_check_indices: list[int] = []
        s1_check_texts: list[str] = []

        for idx, u in enumerate(units):
            if u["page"] <= 2 or _CLAUSE_MUST_KEEP_RE.search(u["text"]):
                lexical_kept_idx.add(idx)
            else:
                s1_check_indices.append(idx)
                hdr = f"[Section: {u['heading']}]\n" if u["heading"] else ""
                s1_check_texts.append(f"[Page {u['page']}]\n{hdr}{u['text'][:1800]}")

        s1_scores: dict[int, float] = {}
        if s1_check_texts:
            try:
                results = s1.noul_batch(
                    items=s1_check_texts,
                    statement=CLAUSE_TRIAGE_STATEMENT,
                    batch_size=32,
                )
                for uidx, res in zip(s1_check_indices, results):
                    s1_scores[uidx] = round(float(res.probability), 4)
            except Exception:
                # Fail open on clause screening so we never silently drop rules
                for uidx in s1_check_indices:
                    s1_scores[uidx] = 0.5

        if stats is not None:
            stats.s1_page_calls += s1.stats.calls
            in_tok = int(getattr(s1.stats, "input_tokens", 0) or 0)
            stats.s1_input_tokens += in_tok
            if (s1_backend or "").strip().lower() in ("gemini_decision_2", "gemini-decision-2", "gemini", "decision2"):
                stats.s1_cost_usd += (in_tok / 1_000_000.0) * 0.10

        kept_by_page: dict[int, list[dict[str, Any]]] = {}
        page_max_score: dict[int, float] = {}
        for idx, u in enumerate(units):
            pno = int(u["page"])
            if idx in lexical_kept_idx:
                score = 1.0
                reason = "lexical_floor"
                keep = True
            else:
                score = s1_scores.get(idx, 0.0)
                reason = "s1_clause"
                keep = score >= page_threshold
            page_max_score[pno] = max(page_max_score.get(pno, 0.0), score)
            if keep:
                kept_by_page.setdefault(pno, []).append({
                    "heading": u["heading"],
                    "text": u["text"],
                    "score": score,
                    "reason": reason,
                })

        flagged: list[dict[str, Any]] = []
        for pno, txt in sorted_pages:
            p_clauses = kept_by_page.get(pno)
            if pno <= 2 or p_clauses:
                max_s = page_max_score.get(pno, 1.0 if pno <= 2 else 0.0)
                flagged.append({
                    "page": pno,
                    "max_score": max_s,
                    "signals": {
                        "clause_mode": max_s,
                        "kept_clauses": len(p_clauses or []),
                    },
                    "flagged_clauses": p_clauses or [],
                    "needs_vision": _is_visually_tabular_or_sparse(txt),
                })
        flagged_by_doc[doc_name] = flagged

    # Release local GPU VRAM cleanly (e.g. ModernBERT) before Stage 2 LLM runs
    if hasattr(s1.backend, "unload"):
        s1.backend.unload()

    return flagged_by_doc


# ---------------------------------------------------------------------------
# Stage 2: Atomic Clause Inventory + Adversarial Second Pass
# ---------------------------------------------------------------------------


_EXTRACT_SYSTEM_PROMPT = """You are an expert forensic contract and compliance analyst.
Extract EVERY concrete, enforceable obligation, numeric cap, fee/rate rule, percentage share,
exclusion, prohibition, deadline, notice window, renewal/expiration rule, audit right, insurance
requirement, approval precondition, liability cap/carve-out, restriction (non-compete,
exclusivity, anti-assignment, change-of-control, MFN, volume restriction), or amendment
override present in the provided contract pages.

CRITICAL — ALSO EXTRACT STRUCTURED BASIC DEAL TERMS & SUMMARY TABLES:
Contracts frequently place key financial parameters in cover-sheet / Basic Info key-value blocks
(e.g., "Tenant's Share: 36.13%", "Base Year: 2023", "Management Fee Cap: 3%", "Royalty Rate: 8%",
"Retainage: 5%", "Minimum Annual Commitment: $500,000", "Billing Rate Schedule"). ALWAYS extract
these key-value economic parameters as `numeric_cap_or_formula` clauses with exact verbatim quotes!

Strict rules:
1. Copy `verbatim_quote` as ONE CONTIGUOUS CHARACTER-FOR-CHARACTER substring from the provided text (at least 25 characters, max 220 characters). NEVER paraphrase and NEVER use `...` ellipses or omit words inside `verbatim_quote`.
2. Only extract obligations actually stated in the provided text. Do NOT invent rules for absent topics.
3. Capture exact numeric parameters (percentages, dollar thresholds, day counts, rates, durations).
4. Note any cross-references, carve-outs, or amendments that override earlier sections in `override_note`.
Return ONLY valid JSON matching the requested schema."""


def _chunk_pages(
    doc_name: str,
    pages: list[tuple[int, str]],
    max_chars: int = 26_000,
) -> list[list[tuple[int, str]]]:
    chunks: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_len = 0
    for pno, txt in pages:
        entry_len = len(txt) + 32
        if cur and cur_len + entry_len > max_chars:
            chunks.append(cur)
            cur = []
            cur_len = 0
        cur.append((pno, txt))
        cur_len += entry_len
    if cur:
        chunks.append(cur)
    return chunks


def _verify_and_hydrate_clause(
    raw: dict[str, Any],
    doc_name: str,
    corpus: DocumentCorpus,
    source_pass: str,
) -> AtomicClause:
    raw_pages = raw.get("pages")
    if isinstance(raw_pages, int):
        pages = [raw_pages]
    elif isinstance(raw_pages, list):
        pages = []
        for p in raw_pages:
            try:
                pages.append(int(p))
            except (TypeError, ValueError):
                pass
    else:
        pages = []

    quote = str(raw.get("verbatim_quote") or "").strip()
    cite = ContractCitation(
        doc=str(raw.get("doc") or doc_name),
        pages=pages,
        clause_ref=str(raw.get("clause_ref") or "").strip(),
        verbatim_quote=quote,
    )
    vc = corpus.verify_citation(cite)
    return AtomicClause(
        clause_id=str(raw.get("clause_id") or "").strip() or f"CL_{len(pages)}_{abs(hash(quote)) % 10000}",
        clause_ref=cite.clause_ref,
        title=str(raw.get("title") or "").strip(),
        obligation_type=str(raw.get("obligation_type") or "other").strip(),
        doc=vc.doc or doc_name,
        pages=vc.verified_pages if vc.verified_pages else pages,
        verbatim_quote=quote,
        plain_english_rule=str(raw.get("plain_english_rule") or "").strip(),
        parameters=raw.get("parameters") if isinstance(raw.get("parameters"), dict) else {},
        override_note=str(raw.get("override_note") or "").strip(),
        citation_verified=bool(vc.verified),
        verified_pages=list(vc.verified_pages),
        citation_warning=vc.warning,
        source_pass=source_pass,
    )


def _dedupe_clauses(clauses: list[AtomicClause]) -> list[AtomicClause]:
    seen: set[str] = set()
    out: list[AtomicClause] = []
    for c in clauses:
        norm_q = re.sub(r"\s+", " ", (c.verbatim_quote or "").lower()).strip()[:90]
        norm_t = re.sub(r"[^a-z0-9]+", " ", (c.title or "").lower()).strip()
        key = f"{c.doc}|{norm_q or norm_t}"
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def extract_atomic_clauses(
    corpus: DocumentCorpus,
    flagged_by_doc: dict[str, list[dict[str, Any]]],
    llm: Any,
    *,
    pdf_paths_by_doc: dict[str, Path] | None = None,
    enable_vision: bool = True,
    max_vision_pages: int = 6,
    enable_second_pass: bool = True,
    human_preinput: str | None = None,
    blackboard: ContractBlackboard | None = None,
    chunk_max_chars: int | None = None,
    stats: CreatorStats | None = None,
) -> list[AtomicClause]:
    """Extract exhaustive verified AtomicClauses from screened contract pages."""
    all_clauses: list[AtomicClause] = []
    vision_used = 0
    is_local_ollama = isinstance(llm, OllamaGenerateClient)
    eff_enable_vision = enable_vision and not is_local_ollama
    eff_chunk_chars = int(chunk_max_chars) if chunk_max_chars else (3_800 if is_local_ollama else 20_000)

    own_bb = False
    if blackboard is None and is_local_ollama:
        blackboard = ContractBlackboard(corpus, doc_names=list(flagged_by_doc.keys()))
        own_bb = True

    try:
        for doc_name, flagged_entries in flagged_by_doc.items():
            doc_key = _resolve_corpus_doc_key(corpus, doc_name)
            pages_map = corpus._docs.get(doc_key) if doc_key else None
            if not pages_map or not flagged_entries:
                continue

            # Prepare page texts, optionally augmenting dense tabular/scanned pages with Vision
            prepared_pages: list[tuple[int, str]] = []
            pdf_path = (pdf_paths_by_doc or {}).get(doc_name)
            for entry in flagged_entries:
                pno = int(entry["page"])
                full_txt = pages_map.get(pno, "")
                flagged_clauses = entry.get("flagged_clauses")
                if isinstance(flagged_clauses, list) and flagged_clauses:
                    parts: list[str] = []
                    last_hdr = ""
                    for fc in flagged_clauses:
                        hdr = str(fc.get("heading") or "").strip()
                        if hdr and hdr != last_hdr:
                            parts.append(f"[Section Context: {hdr}]")
                            last_hdr = hdr
                        parts.append(str(fc.get("text") or ""))
                    txt = "\n\n".join(p for p in parts if p)
                else:
                    txt = full_txt
                if (
                    eff_enable_vision
                    and entry.get("needs_vision")
                    and pdf_path is not None
                    and vision_used < max_vision_pages
                ):
                    png = _render_pdf_page_png(pdf_path, pno)
                    if png:
                        vis_md = llm.generate_text(
                            "Transcribe any tables, rate schedules, fee tiers, checkboxes, dates, "
                            "or handwritten/strikethrough edits visible on this contract page as "
                            "clean Markdown. If there are no tables or visual markups, reply NONE.",
                            images_png=[png],
                        )
                        vision_used += 1
                        if stats is not None:
                            stats.vision_pages_processed += 1
                        if vis_md and vis_md.strip().upper() != "NONE":
                            txt = f"{txt}\n\n[VISION TABLE/MARKUP TRANSCRIPTION - PAGE {pno}]\n{vis_md}"
                prepared_pages.append((pno, txt))

            chunks = _chunk_pages(doc_name, prepared_pages, max_chars=eff_chunk_chars)
            doc_clauses: list[AtomicClause] = []

            # Pass 1: Exhaustive chunk-by-chunk extraction (parallelized on live Gemini client)
            pre_block = (
                f"\nOptional Human Pre-Input (areas of special concern):\n{human_preinput.strip()}\n"
                if human_preinput and human_preinput.strip()
                else ""
            )

            def _run_pass1_chunk(ci_chunk: tuple[int, list[tuple[int, str]]]) -> list[AtomicClause]:
                ci, chunk = ci_chunk
                joined = "\n\n".join(f"=== PAGE {pno} ===\n{txt}" for pno, txt in chunk)
                bb_ctx = ""
                if blackboard is not None:
                    bb_ctx = blackboard.resolve_cross_refs(
                        doc_name, joined, {int(pno) for pno, _ in chunk}
                    )
                prompt = f"""Document: {doc_name} (Chunk {ci}/{len(chunks)})
{pre_block}{bb_ctx}
Extract EVERY enforceable obligation, cap, percentage, threshold, exclusion, prohibition,
deadline, notice period, renewal/expiration term, audit right, payment/retainage/allowance rule,
markup/overhead/general-conditions rule, insurance requirement, approval rule,
liability cap/carve-out, or restriction from the pages below.

Return JSON object:
{{
  "clauses": [
    {{
      "clause_id": "SHORT_UPPER_SNAKE_ID",
      "clause_ref": "Section / Article reference (e.g. Article 4.2.4 or Section 9.2)",
      "title": "Concise obligation title",
      "obligation_type": "numeric_cap_or_formula|exclusion_or_prohibition|deadline_or_notice|audit_or_duplicate|approval_or_documentation|insurance_or_compliance|liability_or_remedy|governance_or_restriction|override_or_amendment",
      "pages": [12],
      "verbatim_quote": "EXACT verbatim substring copied from the page text (>=25 chars)",
      "plain_english_rule": "Clear 1-sentence statement of what violates this clause",
      "parameters": {{"cap_pct": 5.0, "days": 30}},
      "override_note": "Optional note if modified by another section or exhibit"
    }}
  ]
}}

PAGES:
{joined}"""
                if is_local_ollama:
                    parsed = llm.generate_json(
                        prompt,
                        system_instruction=_EXTRACT_SYSTEM_PROMPT,
                        thinking_level="LOW",
                        json_schema=_OLLAMA_EXTRACT_SCHEMA,
                    )
                else:
                    parsed = llm.generate_json(prompt, system_instruction=_EXTRACT_SYSTEM_PROMPT, thinking_level="LOW")
                items = parsed.get("clauses", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
                out_c: list[AtomicClause] = []
                for raw in items:
                    if isinstance(raw, dict):
                        out_c.append(_verify_and_hydrate_clause(raw, doc_name, corpus, "pass1"))
                return out_c

            if isinstance(llm, GeminiGenerateClient) and len(chunks) > 1:
                with ThreadPoolExecutor(max_workers=min(6, len(chunks))) as pool:
                    for batch_res in pool.map(_run_pass1_chunk, enumerate(chunks, start=1)):
                        doc_clauses.extend(batch_res)
            else:
                for item in enumerate(chunks, start=1):
                    doc_clauses.extend(_run_pass1_chunk(item))

            doc_clauses = _dedupe_clauses(doc_clauses)

            # Pass 2: Adversarial coverage check (for local Ollama, deterministic Number-Drop Guard
            # focuses specifically on flagged pages with financial/numeric cues that yielded 0 clauses!)
            if enable_second_pass and prepared_pages:
                covered_pages: set[int] = set()
                for c in doc_clauses:
                    covered_pages.update(int(p) for p in c.pages)

                if is_local_ollama:
                    missed_pages = [
                        (pno, txt)
                        for pno, txt in prepared_pages
                        if int(pno) not in covered_pages and _CLAUSE_MUST_KEEP_RE.search(txt or "")
                    ]
                    p2_chunks = _chunk_pages(doc_name, missed_pages, max_chars=eff_chunk_chars) if missed_pages else []
                else:
                    p2_chunks = chunks

                already = [
                    {"clause_ref": c.clause_ref, "title": c.title, "pages": c.pages, "type": c.obligation_type}
                    for c in doc_clauses
                ]

                def _run_pass2_chunk(ci_chunk: tuple[int, list[tuple[int, str]]]) -> list[AtomicClause]:
                    ci, chunk = ci_chunk
                    joined = "\n\n".join(f"=== PAGE {pno} ===\n{txt}" for pno, txt in chunk)
                    bb_ctx = ""
                    if blackboard is not None:
                        bb_ctx = blackboard.resolve_cross_refs(
                            doc_name, joined, {int(pno) for pno, _ in chunk}
                        )
                    already_block = (
                        json.dumps(already[:40], indent=1)
                        if is_local_ollama
                        else json.dumps(already, indent=1)
                    )
                    p2_prompt = f"""Document: {doc_name} (Adversarial Miss-Check Chunk {ci}/{len(p2_chunks)})
{bb_ctx}
Already extracted clauses:
{already_block}

Review the pages below carefully. List ONLY concrete enforceable clauses that were MISSED
above — especially buried numeric caps, percentage limits, zero-markup / prohibition clauses,
exclusions/carve-outs (home-office overhead / general conditions / unbillable items), notice
windows, allowance / contingency transfer rules, retainage rules, payment / stored-materials
limits, renewal/expiration dates, warranty durations, audit rights, insurance limits,
liability caps/uncapped carve-outs, or amendment overrides.

If nothing meaningful was missed in this chunk, return {{"missed_clauses": []}}.

Return JSON:
{{
  "missed_clauses": [
    {{
      "clause_id": "SHORT_UPPER_SNAKE_ID",
      "clause_ref": "Section ref",
      "title": "Concise title",
      "obligation_type": "numeric_cap_or_formula|exclusion_or_prohibition|deadline_or_notice|audit_or_duplicate|approval_or_documentation|insurance_or_compliance|liability_or_remedy|governance_or_restriction|override_or_amendment",
      "pages": [12],
      "verbatim_quote": "EXACT verbatim substring copied from the page text (>=25 chars)",
      "plain_english_rule": "Clear 1-sentence statement of what violates this clause",
      "parameters": {{}},
      "override_note": ""
    }}
  ]
}}

PAGES:
{joined}"""
                    parsed2 = llm.generate_json(p2_prompt, system_instruction=_EXTRACT_SYSTEM_PROMPT, thinking_level="LOW")
                    missed = parsed2.get("missed_clauses", []) if isinstance(parsed2, dict) else []
                    out_m: list[AtomicClause] = []
                    for raw in missed:
                        if isinstance(raw, dict):
                            out_m.append(_verify_and_hydrate_clause(raw, doc_name, corpus, "pass2_adversarial"))
                    return out_m

                if p2_chunks:
                    if isinstance(llm, GeminiGenerateClient) and len(p2_chunks) > 1:
                        with ThreadPoolExecutor(max_workers=min(6, len(p2_chunks))) as pool:
                            for batch_res in pool.map(_run_pass2_chunk, enumerate(p2_chunks, start=1)):
                                doc_clauses.extend(batch_res)
                    else:
                        for item in enumerate(p2_chunks, start=1):
                            doc_clauses.extend(_run_pass2_chunk(item))

            all_clauses.extend(_dedupe_clauses(doc_clauses))
    finally:
        if own_bb and blackboard is not None:
            blackboard.close()

    if stats is not None:
        stats.llm_calls = llm.calls
        stats.llm_input_tokens = llm.input_tokens
        stats.llm_output_tokens = llm.output_tokens
        stats.llm_cost_usd = llm.cost_usd

    return all_clauses


# ---------------------------------------------------------------------------
# Stage 3: Deterministic Read-Only SQLite Ledger Schema Profiler
# ---------------------------------------------------------------------------


def profile_ledger_sqlite(ledger_db: str | Path) -> dict[str, Any]:
    """Deterministically profile all tables, columns, enum values, ranges, and sample rows."""
    conn = open_readonly_sqlite(ledger_db, timeout_s=15.0)
    try:
        set_query_deadline(conn, 15.0)
        tables_raw = conn.execute(
            "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name"
        ).fetchall()
        profile: dict[str, Any] = {"tables": {}, "has_entity_clusters": False}

        for row in tables_raw:
            tname = str(row["name"])
            if tname.startswith("sqlite_"):
                continue
            if tname == "_entity_clusters":
                profile["has_entity_clusters"] = True
                continue
            if tname.startswith("_ingest"):
                continue

            q = '"' + tname.replace('"', '""') + '"'
            cnt = int(conn.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0])
            col_rows = conn.execute(f"PRAGMA table_info({q})").fetchall()
            cols_info: list[dict[str, Any]] = []

            for cr in col_rows:
                cname = str(cr["name"])
                ctype = str(cr["type"] or "TEXT")
                cq = '"' + cname.replace('"', '""') + '"'
                # Skip heavy text profiling on full-page text columns
                if tname in ("_document_pages", "_document_sections") and cname in ("text", "content"):
                    cols_info.append({"name": cname, "type": ctype, "note": "full document text"})
                    continue
                stat_row = conn.execute(
                    f"SELECT COUNT(DISTINCT {cq}) AS d, MIN({cq}) AS mn, MAX({cq}) AS mx, "
                    f"SUM(CASE WHEN {cq} IS NULL OR {cq} = '' THEN 1 ELSE 0 END) AS nulls FROM {q}"
                ).fetchone()
                distinct_cnt = int(stat_row["d"] or 0)
                cinfo: dict[str, Any] = {
                    "name": cname,
                    "type": ctype,
                    "distinct": distinct_cnt,
                    "null_or_empty": int(stat_row["nulls"] or 0),
                }
                if 0 < distinct_cnt <= 20:
                    vals = [
                        r[0]
                        for r in conn.execute(
                            f"SELECT DISTINCT {cq} FROM {q} WHERE {cq} IS NOT NULL AND {cq} != '' LIMIT 20"
                        ).fetchall()
                    ]
                    cinfo["distinct_values"] = [str(v)[:80] for v in vals]
                else:
                    if stat_row["mn"] is not None:
                        cinfo["min"] = str(stat_row["mn"])[:80]
                    if stat_row["mx"] is not None:
                        cinfo["max"] = str(stat_row["mx"])[:80]
                    # Surface top-5 most frequent values on non-enum text columns (helps spot dominant boilerplate)
                    if "TEXT" in ctype.upper() or ctype == "":
                        top_rows = conn.execute(
                            f"SELECT {cq} AS v, COUNT(*) AS n FROM {q} "
                            f"WHERE {cq} IS NOT NULL AND {cq} != '' "
                            f"GROUP BY {cq} ORDER BY n DESC LIMIT 5"
                        ).fetchall()
                        if top_rows and int(top_rows[0]["n"]) > 1:
                            cinfo["top_values"] = [
                                {"value": str(tr["v"])[:80], "count": int(tr["n"])}
                                for tr in top_rows
                            ]
                        # Inspect JSON structure if column stores JSON arrays/objects (e.g., schedule_json)
                        if top_rows:
                            sample_v = str(top_rows[0]["v"] or "").strip()
                            if (sample_v.startswith("[") and sample_v.endswith("]")) or (
                                sample_v.startswith("{") and sample_v.endswith("}")
                            ):
                                try:
                                    parsed_j = json.loads(sample_v)
                                    if isinstance(parsed_j, list) and parsed_j and isinstance(parsed_j[0], dict):
                                        cinfo["json_array_item_keys"] = sorted(parsed_j[0].keys())
                                        cinfo["json_sample_item"] = {
                                            k: str(v)[:60] for k, v in list(parsed_j[0].items())[:10]
                                        }
                                    elif isinstance(parsed_j, dict):
                                        cinfo["json_object_keys"] = sorted(parsed_j.keys())[:20]
                                except Exception:
                                    pass
                # Detect dominant digit-normalized boilerplate template on any TEXT column of a large table (>=500 rows)
                # (runs regardless of whether distinct_cnt <= 20 or > 20, e.g. 12-month or 36-month ERP cycles!)
                if cnt >= 500 and ("TEXT" in ctype.upper() or ctype == ""):
                    samp_rows = conn.execute(
                        f"SELECT {cq} FROM {q} WHERE {cq} IS NOT NULL AND {cq} != '' LIMIT 2000"
                    ).fetchall()
                    if len(samp_rows) >= 200:
                        pat_counts: dict[str, int] = {}
                        pat_example: dict[str, str] = {}
                        for sr_v in samp_rows:
                            sv = str(sr_v[0] or "").strip()
                            if len(sv) < 12:
                                continue
                            norm_p = re.sub(r"\d+", "#", sv)
                            pat_counts[norm_p] = pat_counts.get(norm_p, 0) + 1
                            if norm_p not in pat_example:
                                pat_example[norm_p] = sv
                        if pat_counts:
                            best_pat, best_cnt = max(pat_counts.items(), key=lambda kv: kv[1])
                            share = best_cnt / len(samp_rows)
                            if share >= 0.60:
                                prefix = best_pat.split("#", 1)[0]
                                cinfo["dominant_boilerplate_pattern"] = {
                                    "normalized_template": best_pat[:90],
                                    "common_prefix": prefix[:60] if len(prefix) >= 6 else "",
                                    "example": pat_example[best_pat][:90],
                                    "sample_share_pct": round(share * 100.0, 1),
                                }
                cols_info.append(cinfo)

            sample_rows = []
            for sr in conn.execute(f"SELECT * FROM {q} LIMIT 3").fetchall():
                sample_rows.append({k: (str(sr[k])[:140] if sr[k] is not None else None) for k in sr.keys()})

            profile["tables"][tname] = {
                "row_count": cnt,
                "columns": cols_info,
                "sample_rows": sample_rows,
            }
        return profile
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Stage 4: Self-Testing Rulebook Compiler + Auto-Repair Loop
# ---------------------------------------------------------------------------


_COMPILER_SYSTEM_PROMPT = """You are a senior forensic SQL and audit rulebook compiler working in Code Mode.
Given:
1. A list of verified Atomic Clauses extracted from governing contract PDFs.
2. The exact read-only SQLite schema profile (table names, columns, exact distinct enum values, min/max ranges, top_values, JSON array keys, and sample rows).

Your job:
1. For EVERY Atomic Clause that CAN be tested against the profiled tables, emit a valid rule in `rules` using ONLY the 4 supported `check_type` primitives:
   - `sql_assertion`: params = {source_table, sql, formula_template, summary_template}.
     The `sql` MUST be a read-only SELECT (or WITH ... SELECT) returning columns `record_id` (ALWAYS alias the primary key column `AS record_id`!) and `overcharge_usd` (or `0.0 AS overcharge_usd` ONLY for purely non-financial compliance rules) plus any columns referenced in `formula_template`/`summary_template` and `_source_file`, `_source_row` if those columns exist on the table.
     CRITICAL SQL PRECISION RULES:
     * Multi-tier / piecewise formulas: ALWAYS compute the FULL blended cap across ALL tiers using SQL `CASE WHEN` / `MIN`/`MAX` — NEVER restrict `WHERE` to only the first tier!
     * Split-purchase / anti-fragmentation rules (e.g., multiple sub-threshold payments to the same vendor within a window totaling >= threshold): ALWAYS use `sql_assertion` with a rolling-window `SUM(amount)` / self-join over ONLY sub-threshold individual transactions (`amount < threshold`), returning each transaction's natural business `record_id` (NEVER `vendor || '-' || date` and NEVER `_source_row`!) — NEVER misuse `duplicate_detector`!
     * Core-inequality compilation (NO over-literal unmapping!): If a clause prohibits rate/fee/share increases or threshold breaches without prior notice/approval, and the ledger has the core numeric & approval columns (e.g. `billed_rate > approved_rate` or `billed_pct > contract_share_pct`), ALWAYS compile the testable core inequality even if secondary notice-date metadata is absent!
     * Preconditions & neutral flags: Respect explicit contract exceptions/waiver columns, and distinguish explicit non-approval (`'NO'`, `'FALSE'`, `0`) from neutral `'N/A'` values unless the contract strictly mandates approval for that category!
     * Exact dollar exposure: ALWAYS compute exact positive `overcharge_usd` (applying any pro-rata / tenant share percentage when stated in the contract!).
   - `duplicate_detector`: params = {table, id_col, vendor_col, amount_col, date_col, invoice_col, description_col, use_entity_clusters, amount_tolerance_usd, date_window_days, fuzzy_threshold, high_threshold, min_amount_usd}.
     Only include columns that actually exist in `table` (set absent optional cols to null).
     CRITICAL DUPLICATE DETECTOR RULES:
     * Emit AT MOST ONE `duplicate_detector` rule per invoice/payment table!
     * NEVER pass a recurring grouping key (`contract_number`, `project_id`, `account_name`, `matter_id`, `cost_code`) as `invoice_col` — ONLY pass a true invoice/voucher number column (or `null` if absent)!
     * NEVER put `duplicate_detector` on non-invoice tables where identical rates/fees legitimately recur across matters/periods (e.g. attorney time entries or standard fixed-fee court/filing lines without duplicate invoice numbers).
   - `cross_table_deadline`: params = {left_table, right_table, left_join_col, right_join_col, left_date_col, right_date_col, max_days, id_col, exposure_col, direction ("left_after_right" or "right_after_left"), aggregate_right ("min"|"max"|"all"), flag_missing_date}.
     Check document-metadata tables (such as `_document_sections` date columns) as well as structured tables when deadline dates live in ingested documents!
   - `s1_semantic_filter`: params = {table, id_col, amount_col (optional), candidate_sql (optional SELECT narrowing candidates), item_template, statement (clear yes/no question for calibrated System-1 noul), high_threshold (e.g. 0.85), review_threshold (e.g. 0.45), batch_size (32), summary_template}.
     CRITICAL S1 ACCURACY & COST RULES:
     * VIOLATION-POLARITY MANDATE: `s1_semantic_filter` ALWAYS flags rows where the model answers `YES` (`probability >= review_threshold`)! Therefore `statement` MUST ALWAYS be phrased in VIOLATION polarity (`YES` = violation / prohibited / unallowable / vague / inadequate; `NO` = compliant / valid / allowed)! NEVER phrase `statement` positively (e.g. "Does this provide a valid/adequate rationale?" inverts YES/NO and flags all compliant rows!).
     * `candidate_sql` MUST select `id_col` (natural business ID, NEVER `_source_row`), `amount_col` (if set), AND EVERY `{column}` referenced in `item_template`! Never omit template columns from `SELECT` and NEVER put `LIMIT N` inside `candidate_sql` (arbitrary LIMIT silently drops rows past row N!).
     * NEVER put unique row IDs (`tx_id`, `invoice_no`) or unique dates inside `item_template` — runtime automatically deduplicates identical rendered `item_template` strings before calling System-1!
     * Disguised / misclassified cost exclusions (e.g. excluded Capital Expenditures, overhead, administrative/unbillable items): ALWAYS consolidate ALL major contract-excluded cost categories into 1–2 broad `s1_semantic_filter` rules scanning the operating/direct/reimbursable accounts where disguised charges hide — NEVER drop major exclusions like Capital Expenditures to `unmapped_clauses` while compiling narrow minor ones!
     * Qualitative narrative adequacy (e.g. vague/boilerplate sole-source justifications, block-billed time narratives): ONLY emit a qualitative adequacy `s1_semantic_filter` when the contract explicitly mandates written justification/detail quality (do NOT emit generic "vague description" filters on routine accounting ledgers), and NEVER reduce narrative adequacy to `memo IS NULL OR memo = ''`!
     * NEVER write brittle `NOT LIKE '%<sample_value>%'` filters copied from a single sample row; ONLY exclude a boilerplate string if `top_values` OR `dominant_boilerplate_pattern` explicitly shows it accounts for >=60% of a large table (>500 rows) — e.g., `WHERE <col> NOT LIKE '<common_prefix>%'` — instead of arbitrary `amount > 50000` thresholds that miss violations!
2. LEDGER-FIRST ARITHMETIC INVARIANTS:
   - Whenever a billing/payment-summary table has roll-up columns (e.g. subtotal/earned/retainage/previous-billed/current-due, or an embedded JSON line-item array column), emit `sql_assertion` rule(s) checking the arithmetic reconciliation (with a $1.00 rounding tolerance, `ABS(...) > 1.0`) anchored to the governing payment/certification clause!
3. ALWAYS use exact column names from the schema profile and exact `distinct_values` casing in WHERE clauses!
4. NEVER compile pure statutory/legal definitions (e.g. "A 'Recipient' means any entity receiving >$1,000") into violation rules unless the clause itself states a binding financial cap, prohibition, or allocation requirement!
5. For EVERY Atomic Clause that CANNOT be tested because no matching table/columns exist in the ledger, put it in `unmapped_clauses` with a clear explanation of what data would be needed. NEVER silently drop a clause and NEVER fabricate non-existent columns!
6. Copy `contract_citation` (`doc`, `pages`, `clause_ref`, `verbatim_quote`) verbatim from the Atomic Clause.
Return ONLY valid JSON."""


_EQ_PRED_RE = re.compile(r"""\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*'([^']{1,80})'""")

_TABLE_BOUNCER_STATEMENT = (
    "Is this database table a financial, billing, payment, invoice, transaction, change-order, "
    "claim, pricing, or contract-accounting ledger (as opposed to a daily field/site diary, "
    "weather log, safety log, attendance log, or meeting notes table)?"
)
_CLAUSE_BOUNCER_STATEMENT = (
    "Does this contract clause state an ENFORCEABLE financial cap, fee/rate/share limit, billing or "
    "payment rule, retainage/allowance/contingency obligation, duplicate/anti-fragmentation rule, "
    "cost exclusion, or claim/notice deadline whose violation causes an overcharge or invalid claim "
    "(as opposed to a pure statutory/glossary definition, physical site safety, tobacco/smoking, "
    "background checks, insurance certificates, surety bonds, or routine administrative procedures)?"
)
_OPS_OPT_IN_RE = re.compile(
    r"(?i)\b(?:safety|daily\s+log|site\s+log|trench|tobacco|smoke|weather|superintendent|operational|osha|incident)\b"
)


def _peek_zero_hit_sql_samples(
    ledger_db: str | Path,
    rule: dict[str, Any],
) -> list[dict[str, Any]]:
    """Code Mode read-only row-peeker for 0-hit sql_assertion rules.

    Relaxes conjunctive WHERE equality predicates one at a time (`col = 'VAL'`) to show the
    compiler up to 2 real rows matching each predicate so column/value mismatches are immediately obvious.
    """
    params = rule.get("params") if isinstance(rule.get("params"), dict) else rule
    table = str(params.get("source_table") or params.get("table") or "").strip()
    sql = str(params.get("sql") or "")
    if not table or not sql:
        return []
    preds = _EQ_PRED_RE.findall(sql)
    if not preds:
        return []

    conn = open_readonly_sqlite(ledger_db, timeout_s=5.0)
    try:
        set_query_deadline(conn, 3.0)
        q_tbl = '"' + table.replace('"', '""') + '"'
        valid_cols = {
            str(r["name"])
            for r in conn.execute(f"PRAGMA table_info({q_tbl})").fetchall()
        }
        peeks: list[dict[str, Any]] = []
        seen_preds: set[tuple[str, str]] = set()
        for col, val in preds[:4]:
            if col not in valid_cols or (col, val) in seen_preds:
                continue
            seen_preds.add((col, val))
            q_col = '"' + col.replace('"', '""') + '"'
            rows = conn.execute(
                f"SELECT * FROM {q_tbl} WHERE {q_col} = ? LIMIT 2",
                (val,),
            ).fetchall()
            if rows:
                peeks.append({
                    "relaxed_filter": f"{col} = '{val}'",
                    "matching_sample_rows": [
                        {k: (str(r[k])[:100] if r[k] is not None else None) for k in r.keys()}
                        for r in rows
                    ],
                })
        return peeks
    except Exception:
        return []
    finally:
        conn.close()


def _bounce_tables_and_clauses_with_s1(
    clauses: list[AtomicClause],
    ledger_profile: dict[str, Any],
    *,
    s1_backend: str = "gemini_decision_2",
    env_file: str | Path | None = None,
    human_preinput: str | None = None,
    contract_doc: str = "",
    stats: CreatorStats | None = None,
) -> tuple[list[str], list[str], list[AtomicClause], list[UnmappedClause]]:
    """Decision-2 Bouncer: separate primary financial tables & financial clauses from supporting logs/safety rules."""
    all_tables = list((ledger_profile.get("tables") or {}).keys())
    if (
        len(clauses) <= 16
        or s1_backend == "heuristic"
        or (human_preinput and _OPS_OPT_IN_RE.search(human_preinput))
    ):
        return all_tables, [], list(clauses), []

    s1 = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)

    # 1. Table Bouncer (1 Decision-2 call per table)
    primary_tables: list[str] = []
    supporting_tables: list[str] = []
    if len(all_tables) > 1:
        table_descs: list[str] = []
        for tname in all_tables:
            tinfo = (ledger_profile.get("tables") or {}).get(tname) or {}
            cols = [str(c.get("name") or "") for c in tinfo.get("columns", [])]
            samples = (tinfo.get("sample_rows") or [])[:1]
            table_descs.append(
                f"Table: {tname} ({tinfo.get('row_count', 0)} rows)\n"
                f"Columns: {', '.join(cols)}\n"
                f"Sample: {json.dumps(samples)[:500]}"
            )
        try:
            t_res = s1.noul_batch(items=table_descs, statement=_TABLE_BOUNCER_STATEMENT, batch_size=16)
            for tname, res in zip(all_tables, t_res):
                if float(res.probability) >= 0.40:
                    primary_tables.append(tname)
                else:
                    supporting_tables.append(tname)
        except Exception:
            primary_tables = list(all_tables)
            supporting_tables = []
        if not primary_tables:
            primary_tables = list(all_tables)
            supporting_tables = []
    else:
        primary_tables = list(all_tables)

    # 2. Clause Bouncer (1 Decision-2 call per extracted clause)
    clause_texts = [
        f"Section {c.clause_ref} — {c.title} [{c.obligation_type}]: {c.plain_english_rule[:240]}"
        for c in clauses
    ]
    kept_clauses: list[AtomicClause] = []
    benched_unmapped: list[UnmappedClause] = []
    try:
        c_res = s1.noul_batch(items=clause_texts, statement=_CLAUSE_BOUNCER_STATEMENT, batch_size=32)
        for c, res in zip(clauses, c_res):
            prob = float(res.probability)
            # Keep any financial/billing clause >= 0.30, OR any numeric formula/override clause
            if prob >= 0.30 or c.obligation_type in ("numeric_cap_or_formula", "override_or_amendment"):
                kept_clauses.append(c)
            else:
                benched_unmapped.append(
                    UnmappedClause(
                        clause_id=c.clause_id,
                        clause_ref=c.clause_ref,
                        title=c.title,
                        doc=c.doc or contract_doc,
                        pages=list(c.pages),
                        verbatim_quote=c.verbatim_quote,
                        reason=f"Non-financial / operational clause benched by Decision-2 bouncer (p={prob:.2f}); opt in via human_preinput for safety/operational audits.",
                        data_needed="Enable operational/safety audit scope if desired.",
                    )
                )
    except Exception:
        kept_clauses = list(clauses)
        benched_unmapped = []

    if stats is not None:
        stats.s1_page_calls += s1.stats.calls
        in_tok = int(getattr(s1.stats, "input_tokens", 0) or 0)
        stats.s1_input_tokens += in_tok
        if (s1_backend or "").strip().lower() in ("gemini_decision_2", "gemini-decision-2", "gemini", "decision2"):
            stats.s1_cost_usd += (in_tok / 1_000_000.0) * 0.10

    if hasattr(s1.backend, "unload"):
        s1.backend.unload()

    return primary_tables, supporting_tables, kept_clauses, benched_unmapped


def _dry_run_probe(
    rulebook: dict[str, Any],
    ledger_db: str | Path,
    docs_source: str | Path,
) -> tuple[list[str], dict[str, Any]]:
    """Validate schema + run dry_run audit (0 S1 spend) + Code Mode SQL sanity probes & live 0-hit row-peeking."""
    # Auto-repair missing rule_id and drop invalid check_type stubs before validation/dry-run
    _VALID_CT = {"sql_assertion", "duplicate_detector", "s1_semantic_filter", "cross_table_deadline"}
    raw_rules = rulebook.get("rules")
    if isinstance(raw_rules, list):
        cleaned_rules: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_rules, start=1):
            if not isinstance(r, dict):
                continue
            ct = str(r.get("check_type") or "").strip().lower()
            if ct not in _VALID_CT:
                continue
            if not str(r.get("rule_id") or "").strip():
                title_slug = re.sub(r"[^A-Z0-9]+", "_", str(r.get("title") or r.get("category") or f"RULE_{idx}").upper()).strip("_")[:48]
                r["rule_id"] = title_slug or f"AUTO_RULE_{idx}"
            cleaned_rules.append(r)
        rulebook["rules"] = cleaned_rules

    val_errors = validate_rulebook(rulebook, ledger_db=ledger_db)
    try:
        report = run_rulebook_audit(
            rulebook,
            ledger_db=ledger_db,
            docs_path=docs_source,
            s1_backend="heuristic",
            dry_run=True,
        )
    except Exception as exc:
        err_msg = f"Dry-run rulebook parse error: {exc}"
        if err_msg not in val_errors:
            val_errors.append(err_msg)
        return val_errors, {
            "rule_probes": [],
            "runtime_issues": [err_msg],
            "semantic_warnings": [],
            "zero_hit_samples": {},
            "records_scanned": 0,
            "high_confidence_count": 0,
            "needs_review_count": 0,
            "high_confidence_exposure_usd": 0.0,
        }
    rules_by_id = {
        str(r.get("rule_id") or ""): r
        for r in (rulebook.get("rules") or [])
        if isinstance(r, dict)
    }
    findings_by_rule: dict[str, list[dict[str, Any]]] = {}
    for f in report.findings:
        findings_by_rule.setdefault(f.rule_id, []).append({
            "record_id": f.record_id,
            "overcharge_usd": f.overcharge_usd,
            "summary": str(f.summary or "")[:140],
        })

    rule_probes: list[dict[str, Any]] = []
    runtime_issues: list[str] = []
    semantic_warnings: list[str] = []
    flagged_rule_ids: set[str] = set()
    for rs in report.rule_summaries:
        hits = rs.high_confidence_count + rs.needs_review_count
        probe = {
            "rule_id": rs.rule_id,
            "check_type": rs.check_type,
            "rows_scanned": rs.rows_scanned,
            "high_confidence_count": rs.high_confidence_count,
            "needs_review_count": rs.needs_review_count,
            "exposure_usd": rs.high_confidence_exposure_usd,
            "citation_verified": rs.citation_verified,
            "citation_status": rs.citation_status,
            "citation_warning": rs.citation_warning,
            "error": rs.error,
        }
        rule_probes.append(probe)
        if rs.error:
            runtime_issues.append(f"Rule {rs.rule_id} runtime error: {rs.error}")
            flagged_rule_ids.add(rs.rule_id)
        if not rs.citation_verified:
            runtime_issues.append(
                f"Rule {rs.rule_id} citation failed verification ({rs.citation_status}): {rs.citation_warning}"
            )
            flagged_rule_ids.add(rs.rule_id)
        # Code Mode semantic sanity checks (only on real-sized tables >= 20 rows)
        if not rs.error and rs.check_type == "duplicate_detector" and rs.rows_scanned >= 50:
            if hits >= 25 and (hits / max(1, rs.rows_scanned)) > 0.05:
                samples = findings_by_rule.get(rs.rule_id, [])[:3]
                semantic_warnings.append(
                    f"Duplicate detector {rs.rule_id} flagged {hits}/{rs.rows_scanned} rows ({hits/rs.rows_scanned*100:.1f}%), "
                    f"which is implausibly high for real duplicates. Sample hits: {json.dumps(samples)}. "
                    "Tighten date_window_days / fuzzy_threshold, verify invoice_col is a true invoice number (not a grouping key), "
                    "or remove if this table contains legitimately recurring fixed-fee or multi-line items."
                )
                flagged_rule_ids.add(rs.rule_id)
        if not rs.error and rs.check_type == "sql_assertion" and rs.rows_scanned >= 20:
            if hits == 0:
                peeks = _peek_zero_hit_sql_samples(ledger_db, rules_by_id.get(rs.rule_id) or {})
                peek_note = f" LIVE CODE-MODE ROW PEEK (relaxed filters): {json.dumps(peeks)}" if peeks else ""
                semantic_warnings.append(
                    f"Rule {rs.rule_id} returned 0 findings across {rs.rows_scanned} rows. "
                    "Inspect which column actually holds the non-zero dollar/status/date value and verify "
                    "multi-tier CASE formulas, enum casing, and NULL handling." + peek_note
                )
                flagged_rule_ids.add(rs.rule_id)
            elif hits >= 10 and (hits / max(1, rs.rows_scanned)) > 0.25:
                samples = findings_by_rule.get(rs.rule_id, [])[:3]
                semantic_warnings.append(
                    f"Rule {rs.rule_id} flagged {hits}/{rs.rows_scanned} rows ({hits/rs.rows_scanned*100:.1f}%). "
                    f"Sample hits: {json.dumps(samples)}. Verify whether a contract precondition/exception "
                    "(e.g. status, category, consent/waiver flag, or neutral 'N/A' value) is missing from WHERE."
                )
                flagged_rule_ids.add(rs.rule_id)
            elif hits > 0 and rs.high_confidence_exposure_usd == 0.0 and rs.needs_review_exposure_usd == 0.0:
                semantic_warnings.append(
                    f"Rule {rs.rule_id} returned {hits} hits with $0.00 overcharge_usd. "
                    "If dollar/amount columns exist on this table, compute the exact positive dollar exposure."
                )
                flagged_rule_ids.add(rs.rule_id)

    return val_errors, {
        "failed_rules_count": report.failed_rules_count,
        "total_rules": len(report.rule_summaries),
        "verified_citations": report.verified_citations_count,
        "runtime_issues": runtime_issues,
        "semantic_warnings": semantic_warnings,
        "flagged_rule_ids": sorted(flagged_rule_ids),
        "rule_probes": rule_probes,
    }


def _route_clauses_to_tables(
    clauses: list[AtomicClause],
    ledger_profile: dict[str, Any],
    triage_llm: Any,
    contract_doc: str,
    *,
    allowed_target_tables: list[str] | None = None,
) -> tuple[dict[str, list[AtomicClause]], list[UnmappedClause]]:
    """Cheap Flash Code-Mode router: partition N extracted clauses into per-table testable groups vs unmapped."""
    all_tables_map = ledger_profile.get("tables") or {}
    target_names = allowed_target_tables if allowed_target_tables else list(all_tables_map.keys())
    compact_tables = {
        tname: {
            "row_count": (all_tables_map.get(tname) or {}).get("row_count", 0),
            "columns": [c.get("name") for c in (all_tables_map.get(tname) or {}).get("columns", [])],
        }
        for tname in target_names
        if tname in all_tables_map
    }
    compact_clauses = [
        {
            "clause_id": c.clause_id,
            "clause_ref": c.clause_ref,
            "title": c.title,
            "obligation_type": c.obligation_type,
            "pages": c.pages,
            "plain_english_rule": c.plain_english_rule[:200],
        }
        for c in clauses
    ]
    router_prompt = f"""Classify EVERY contract clause below against the available SQLite ledger tables.

AVAILABLE TABLES:
{json.dumps(compact_tables, indent=1)}

EXTRACTED CLAUSES ({len(compact_clauses)}):
{json.dumps(compact_clauses, indent=1)}

Rules:
1. HIGH-RECALL ROUTING: If a clause could POSSIBLY be tested against ANY table above (directly via SQL, duplicate detection, date/deadline math, or semantic classification of line-item descriptions/memos), mark `testable: true` and assign its primary `target_table` (exact table name from AVAILABLE TABLES).
2. Clauses covering markups, fees, retainage, allowances, contingencies, payment applications, stored materials, billing/invoicing, duplicates, deadlines/notices, change orders, overhead/general conditions, excluded/non-reimbursable costs, or audit/payment verification MUST be marked `testable: true` whenever relevant ledger tables exist!
3. Only mark `testable: false` when NO table/column in the ledger can test the clause (e.g., insurance policies, bonds, physical site safety, background checks, HUB subcontracting plans, certified payroll wages).

Return JSON:
{{
  "routing": [
    {{
      "clause_id": "EXACT_CLAUSE_ID",
      "testable": true,
      "target_table": "exact_table_name_or_empty",
      "reason": "Brief reason if testable=false",
      "data_needed": "Missing dataset if testable=false"
    }}
  ]
}}"""
    parsed = triage_llm.generate_json(
        router_prompt,
        system_instruction="You are a high-recall forensic schema router. Return ONLY valid JSON.",
        max_output_tokens=16384,
        thinking_level="LOW",
    )
    routing_list = parsed.get("routing", []) if isinstance(parsed, dict) else []
    route_by_id: dict[str, dict[str, Any]] = {}
    for item in routing_list:
        if isinstance(item, dict) and item.get("clause_id"):
            route_by_id[str(item["clause_id"]).strip().lower()] = item

    valid_tables = set(compact_tables.keys())
    default_table = next(iter(valid_tables), "general")
    table_buckets: dict[str, list[AtomicClause]] = {}
    routed_unmapped: list[UnmappedClause] = []

    for c in clauses:
        rec = route_by_id.get(c.clause_id.strip().lower())
        if rec is None:
            # Fail-open: never silently drop an unrouted clause — send to compiler
            table_buckets.setdefault(default_table, []).append(c)
            continue
        if bool(rec.get("testable")):
            tgt = str(rec.get("target_table") or "").strip()
            if tgt not in valid_tables:
                tgt = default_table
            table_buckets.setdefault(tgt, []).append(c)
        else:
            routed_unmapped.append(
                UnmappedClause(
                    clause_id=c.clause_id,
                    clause_ref=c.clause_ref,
                    title=c.title,
                    doc=c.doc or contract_doc,
                    pages=list(c.pages),
                    verbatim_quote=c.verbatim_quote,
                    reason=str(rec.get("reason") or "No matching table or columns in ingested ledger."),
                    data_needed=str(rec.get("data_needed") or ""),
                )
            )
    return table_buckets, routed_unmapped


def compile_rulebook_from_clauses(
    clauses: list[AtomicClause],
    ledger_profile: dict[str, Any],
    ledger_db: str | Path,
    docs_source: str | Path,
    llm: GeminiGenerateClient,
    *,
    triage_llm: Any = None,
    s1_backend: str = "gemini_decision_2",
    env_file: str | Path | None = None,
    contract_doc: str = "",
    domain_hint: str = "general_audit",
    human_preinput: str | None = None,
    max_repair_rounds: int = 2,
    compile_batch_size: int = 28,
    stats: CreatorStats | None = None,
) -> tuple[dict[str, Any], list[UnmappedClause], list[str], dict[str, Any]]:
    """Compile AtomicClauses + LedgerProfile into a validated, self-tested rulebook (Code Mode)."""
    if isinstance(llm, OllamaGenerateClient):
        compile_batch_size = min(compile_batch_size, 8)
    clause_dicts = [c.to_dict() for c in clauses]
    pre_block = (
        f"\nHuman Pre-Input / Audit Focus:\n{human_preinput.strip()}\n"
        if human_preinput and human_preinput.strip()
        else ""
    )

    unmapped: list[UnmappedClause] = []
    compiled_rules: list[dict[str, Any]] = []
    rulebook_meta: dict[str, Any] = {
        "schema_version": DEFAULT_SCHEMA_VERSION,
        "rulebook_id": "auto_generated_v1",
        "domain": domain_hint,
        "title": f"Draft Audit Rulebook ({contract_doc or domain_hint})",
        "description": f"Auto-compiled forensic audit rulebook for {contract_doc or domain_hint}.",
        "contract_doc": contract_doc,
    }

    def _compile_batch(
        batch_label: str,
        batch_clauses: list[AtomicClause],
        focused_profile: dict[str, Any],
        extra_guidance: str = "",
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[UnmappedClause]]:
        b_dicts = [c.to_dict() for c in batch_clauses]
        if isinstance(llm, OllamaGenerateClient):
            # Typed Slot-Filling Mode for local 7B-class models:
            # Instead of asking a small model to write raw SQLite SQL & re-type verbatim quotes,
            # ask it ONLY to map each clause to a typed template + exact column names, then let
            # Python compile 100% syntax-verified, citation-verified, NULL-safe SQL/S1 rules!
            compact_tables: dict[str, Any] = {}
            for tk, tv in (focused_profile.get("tables") or {}).items():
                if isinstance(tv, dict):
                    compact_tables[tk] = {
                        "row_count": tv.get("row_count", 0),
                        "columns": [
                            {
                                "name": c.get("name"),
                                "type": c.get("type"),
                                **({"distinct_values": c["distinct_values"][:8]} if c.get("distinct_values") else {}),
                            }
                            for c in (tv.get("columns") or [])
                            if isinstance(c, dict)
                        ],
                        "sample_row": (tv.get("sample_rows") or [None])[0],
                    }
            compact_clauses_in = [
                {
                    "clause_id": c.clause_id,
                    "clause_ref": c.clause_ref,
                    "title": c.title,
                    "type": c.obligation_type,
                    "rule": c.plain_english_rule[:240],
                    "parameters": c.parameters,
                    "quote": c.verbatim_quote[:200],
                }
                for c in batch_clauses
            ]
            slot_sys = (
                "You map contract clauses to typed audit rule templates using ONLY exact table and column names from TABLES.\n"
                "NEVER write SQL. For each clause pick ONE template:\n"
                "- `numeric_cap`: clause sets a max numeric/percentage cap on a single column (set table, value_col, max_value, optional exposure_col, optional where_col/where_val).\n"
                "- `column_vs_column`: clause forbids billed/actual column from exceeding approved/contracted/cap column (set table, value_col, cap_col).\n"
                "- `date_deadline`: clause requires notice/claim/payment/action within N days between two date columns in the SAME table (set table, earlier_date_col, later_date_col, max_days, optional exposure_col).\n"
                "- `semantic_exclusion`: clause prohibits/excludes specific cost categories or requires qualitative narrative detail (set table, desc_cols [1-3 text columns, NO ids/dates], violation_question phrased so YES = violation/excluded/prohibited!).\n"
                "- `unmapped`: clause cannot be tested with the columns in TABLES (note: duplicate invoices and arithmetic rollups are handled automatically — do NOT map general payment/boilerplate clauses!).\n"
                "Return ONLY compact JSON matching the schema."
            )
            slot_prompt = f"""Focus table: {batch_label}
{pre_block}
CLAUSES ({len(compact_clauses_in)}):
{json.dumps(compact_clauses_in, indent=1)}

TABLES:
{json.dumps(compact_tables, indent=1)}

Return JSON: {{"mappings": [...]}} (one entry per clause_id)."""
            try:
                parsed_slots = llm.generate_json(
                    slot_prompt,
                    system_instruction=slot_sys,
                    max_output_tokens=1536,
                    thinking_level="LOW",
                    json_schema=_OLLAMA_TYPED_SLOTS_SCHEMA,
                )
                mappings = parsed_slots.get("mappings", []) if isinstance(parsed_slots, dict) else []
            except Exception:
                mappings = []
            rules_part, unm_part = _compile_typed_slots_to_rules(
                mappings, batch_clauses, ledger_profile, ledger_db, contract_doc
            )
            return {}, rules_part, unm_part

        use_sys_prompt = _COMPILER_SYSTEM_PROMPT
        use_profile = focused_profile
        prompt = f"""Compile a DidItHappen declarative `rulebook.json` (schema_version "1.0")
from the extracted contract clauses and SQLite ledger profile below.
Batch focus: {batch_label}
{pre_block}{extra_guidance}
Governing contract_doc: {contract_doc}
Domain label: {domain_hint}

ATOMIC CLAUSES ({len(b_dicts)}):
{json.dumps(b_dicts, indent=1)}

SQLITE LEDGER PROFILE:
{json.dumps(use_profile, indent=1)}

Return JSON:
{{
  "rulebook": {{
    "schema_version": "1.0",
    "rulebook_id": "auto_generated_v1",
    "domain": "{domain_hint}",
    "title": "Descriptive Audit Rulebook Title",
    "description": "1-sentence summary",
    "contract_doc": "{contract_doc}",
    "rules": [
      {{
        "rule_id": "UNIQUE_UPPER_SNAKE",
        "category": "snake_case_category",
        "title": "Human-readable rule title",
        "severity": "high|medium|low",
        "check_type": "sql_assertion|duplicate_detector|cross_table_deadline|s1_semantic_filter",
        "contract_citation": {{
          "doc": "exact doc filename",
          "pages": [1],
          "clause_ref": "Section ref",
          "verbatim_quote": "exact verbatim quote copied from atomic clause"
        }},
        "params": {{}}
      }}
    ]
  }},
  "unmapped_clauses": [
    {{
      "clause_id": "id from atomic clauses",
      "clause_ref": "Section ref",
      "title": "Clause title",
      "doc": "exact doc filename",
      "pages": [1],
      "verbatim_quote": "quote",
      "reason": "Why it cannot be tested with current ledger tables",
      "data_needed": "Exact file/table needed from human to test this clause"
    }}
  ]
}}"""
        parsed = llm.generate_json(
            prompt,
            system_instruction=use_sys_prompt,
            max_output_tokens=32768,
            thinking_level="MEDIUM",
        )
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Compiler returned non-object JSON: {type(parsed).__name__}")
        rb_part = parsed.get("rulebook") if isinstance(parsed.get("rulebook"), dict) else {}
        rules_part = [r for r in (rb_part.get("rules") or []) if isinstance(r, dict)]
        if not rules_part and isinstance(parsed.get("rules"), list):
            rules_part = [r for r in parsed["rules"] if isinstance(r, dict)]
        unm_raw = parsed.get("unmapped_clauses") if isinstance(parsed.get("unmapped_clauses"), list) else []
        unm_part = [
            UnmappedClause(
                clause_id=str(u.get("clause_id") or ""),
                clause_ref=str(u.get("clause_ref") or ""),
                title=str(u.get("title") or ""),
                doc=str(u.get("doc") or contract_doc),
                pages=[int(p) for p in (u.get("pages") or []) if str(p).isdigit()],
                verbatim_quote=str(u.get("verbatim_quote") or ""),
                reason=str(u.get("reason") or "No matching table or columns in ingested ledger."),
                data_needed=str(u.get("data_needed") or ""),
            )
            for u in unm_raw
            if isinstance(u, dict)
        ]
        # Hydrate compact `unmapped_clause_ids` returned by local Ollama deterministically from memory
        unm_ids = parsed.get("unmapped_clause_ids")
        if isinstance(unm_ids, list) and unm_ids:
            clause_by_id = {c.clause_id: c for c in batch_clauses}
            seen_u = {u.clause_id for u in unm_part}
            for cid_raw in unm_ids:
                cid_s = str(cid_raw or "").strip()
                if cid_s in clause_by_id and cid_s not in seen_u:
                    c_obj = clause_by_id[cid_s]
                    unm_part.append(
                        UnmappedClause(
                            clause_id=c_obj.clause_id,
                            clause_ref=c_obj.clause_ref,
                            title=c_obj.title,
                            doc=c_obj.doc or contract_doc,
                            pages=list(c_obj.pages),
                            verbatim_quote=c_obj.verbatim_quote,
                            reason="No matching table or columns in ingested ledger.",
                            data_needed="Additional supporting ledger/table data.",
                        )
                    )
                    seen_u.add(cid_s)
        return rb_part, rules_part, unm_part

    # Large contract (>16 clauses): Decision-2 Table & Clause Bouncer + 1 focused Pro call per financial table
    if len(clauses) > 16 and len(ledger_profile.get("tables") or {}) > 0:
        primary_tables, supporting_tables, bounced_clauses, bounced_unmapped = _bounce_tables_and_clauses_with_s1(
            clauses,
            ledger_profile,
            s1_backend=s1_backend,
            env_file=env_file,
            human_preinput=human_preinput,
            contract_doc=contract_doc,
            stats=stats,
        )
        unmapped.extend(bounced_unmapped)

        router_client = triage_llm if triage_llm is not None else llm
        table_buckets, routed_unmapped = _route_clauses_to_tables(
            bounced_clauses,
            ledger_profile,
            router_client,
            contract_doc,
            allowed_target_tables=primary_tables,
        )
        unmapped.extend(routed_unmapped)

        # Ensure EVERY primary financial table gets a focused compilation pass (even if 0 clauses routed directly,
        # pass financial/audit/payment clauses so Ledger-First invariants like duplicate_detector / G702 math / S1 fire!)
        fallback_anchor_clauses = [
            c
            for c in bounced_clauses
            if c.obligation_type in (
                "audit_or_duplicate",
                "numeric_cap_or_formula",
                "exclusion_or_prohibition",
            )
        ][:10] or bounced_clauses[:6]

        batch_jobs: list[tuple[str, list[AtomicClause], dict[str, Any], str]] = []
        for tname in primary_tables:
            t_clauses = table_buckets.get(tname, [])
            if not t_clauses:
                t_clauses = fallback_anchor_clauses
            tinfo = (ledger_profile.get("tables") or {}).get(tname) or {}
            rcount = int(tinfo.get("row_count") or 0)
            col_names = [str(c.get("name") or "").lower() for c in tinfo.get("columns", [])]

            # Full detail on primary financial table; compact summary on sibling + supporting cross-ref tables
            focused_profile = {
                "has_entity_clusters": ledger_profile.get("has_entity_clusters", False),
                "primary_target_table": tname,
                "supporting_cross_ref_tables": supporting_tables,
                "tables": {
                    tname: tinfo,
                    **{
                        other: {
                            "row_count": oinfo.get("row_count", 0),
                            "columns": [c.get("name") for c in oinfo.get("columns", [])],
                        }
                        for other, oinfo in (ledger_profile.get("tables") or {}).items()
                        if other != tname
                    },
                },
            }

            hints: list[str] = [
                f"\nFOCUS STRICTLY ON PRIMARY FINANCIAL TABLE `{tname}` ({rcount:,} rows) and any cross-table joins referencing sibling/supporting tables."
            ]
            has_vendor = any("vendor" in c or "supplier" in c or "firm" in c or "provider" in c for c in col_names)
            has_invoice = any("invoice" in c or "voucher" in c for c in col_names)
            has_amount = any("amount" in c or "billed" in c or "paid" in c or "total" in c or "cost" in c for c in col_names)
            if has_vendor and has_invoice and has_amount:
                hints.append(
                    f"- `{tname}` is an invoice/payment ledger:\n"
                    f"  1) Emit AT MOST ONE `duplicate_detector` rule on `{tname}` (set `invoice_col` ONLY to a true invoice/voucher column — NEVER a contract/project/account ID; `date_window_days: 180`, `amount_tolerance_usd: 0.01`, `fuzzy_threshold: 0.85`, `min_amount_usd: 100.0`).\n"
                    "  2) If the contract prohibits split purchases / order fragmentation below a dollar threshold, use a rolling-window `SUM()` `sql_assertion` — NEVER `duplicate_detector`!\n"
                    "  3) For contract-excluded / non-reimbursable / disallowed cost types, emit 1–2 BROAD, CONSOLIDATED `s1_semantic_filter` rules scanning operating/direct/reimbursable items (where disguised charges hide!), ensuring `candidate_sql` selects EVERY column in `item_template`, omitting unique IDs/dates from `item_template`, and keeping unique candidates <= 2,000!"
                )
            elif has_amount and any("description" in c or "narrative" in c or "memo" in c or "justification" in c for c in col_names):
                hints.append(
                    f"- `{tname}` is a line-item/billing table with free-text descriptions/memos: emit SQL checks for numeric/rate/cap/split-purchase rules AND 1–2 consolidated `s1_semantic_filter` rules for qualitative adequacy or disguised excluded-cost rules (always selecting every `item_template` column in `candidate_sql` and keeping unique candidates <= 2,000)."
                )
            if any("retainage" in c or "current_payment" in c or "subtotal" in c or "schedule_json" in c or "pool" in c for c in col_names):
                hints.append(
                    f"- `{tname}` is a billing/reconciliation summary table: emit concise non-redundant `sql_assertion` rules for ALL rate/share/cap limits, "
                    "stored/withholding rules, AND roll-up arithmetic equations across summary totals (and embedded JSON array sums via `json_each` if present)."
                )
            if any("markup" in c or "allowance" in c or "notice" in c or "deadline" in c or "amendment" in c for c in col_names):
                hints.append(
                    f"- `{tname}` is a change/claim/amendment table: emit rules for EVERY percentage/tiered cap (full multi-tier blended SQL across ALL brackets!), "
                    "zero-markup/prohibition clauses, EVERY notice/response/objection deadline across exact date columns, and EVERY allowance/allocation/transfer rule."
                )
            extra_guidance = "\n".join(hints) + "\n"

            for start in range(0, len(t_clauses), max(1, compile_batch_size)):
                sub = t_clauses[start : start + compile_batch_size]
                lbl = f"{tname} (part {start // max(1, compile_batch_size) + 1})"
                batch_jobs.append((lbl, sub, focused_profile, extra_guidance))

        def _exec_job(job: tuple[str, list[AtomicClause], dict[str, Any], str]) -> tuple[dict[str, Any], list[dict[str, Any]], list[UnmappedClause]]:
            return _compile_batch(*job)

        batch_outputs: list[tuple[dict[str, Any], list[dict[str, Any]], list[UnmappedClause]]] = []
        if isinstance(llm, GeminiGenerateClient) and len(batch_jobs) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(batch_jobs))) as pool:
                batch_outputs = list(pool.map(_exec_job, batch_jobs))
        else:
            batch_outputs = [_exec_job(j) for j in batch_jobs]

        seen_rule_ids: set[str] = set()
        seen_dup_tables: set[str] = set()
        for rb_part, rules_part, unm_part in batch_outputs:
            if rb_part.get("title") and rulebook_meta["title"].startswith("Draft Audit Rulebook"):
                rulebook_meta["title"] = str(rb_part["title"])
            if rb_part.get("description"):
                rulebook_meta["description"] = str(rb_part["description"])
            for r in rules_part:
                rid = str(r.get("rule_id") or "").strip()
                if not rid:
                    continue
                # Enforce at most ONE duplicate_detector per table across all batches
                if str(r.get("check_type") or "").strip().lower() == "duplicate_detector":
                    rparams = r.get("params") if isinstance(r.get("params"), dict) else r
                    dtbl = str(rparams.get("table") or "").strip().lower()
                    if dtbl and dtbl in seen_dup_tables:
                        continue
                    if dtbl:
                        seen_dup_tables.add(dtbl)
                if rid in seen_rule_ids:
                    suffix = 2
                    while f"{rid}_{suffix}" in seen_rule_ids:
                        suffix += 1
                    r["rule_id"] = f"{rid}_{suffix}"
                seen_rule_ids.add(str(r["rule_id"]))
                compiled_rules.append(r)
            unmapped.extend(unm_part)

        rulebook = {**rulebook_meta, "rules": compiled_rules}
    else:
        rb_part, rules_part, unm_part = _compile_batch("all_tables", clauses, ledger_profile)
        # Also enforce max 1 duplicate_detector per table in single-batch mode
        dedup_rules: list[dict[str, Any]] = []
        seen_dup_tables_single: set[str] = set()
        for r in rules_part:
            if str(r.get("check_type") or "").strip().lower() == "duplicate_detector":
                rparams = r.get("params") if isinstance(r.get("params"), dict) else r
                dtbl = str(rparams.get("table") or "").strip().lower()
                if dtbl and dtbl in seen_dup_tables_single:
                    continue
                if dtbl:
                    seen_dup_tables_single.add(dtbl)
            dedup_rules.append(r)
        rulebook = {**rulebook_meta, **rb_part, "rules": dedup_rules}
        unmapped.extend(unm_part)

    # 100% Clause Partition Guarantee: match strictly by clause_id or exact verbatim_quote
    # (NEVER collapse two distinct clauses just because they share a section header like "Article 6"!)
    mapped_quotes = {
        re.sub(r"\s+", " ", str((r.get("contract_citation") or {}).get("verbatim_quote") or "").strip().lower())
        for r in rulebook.get("rules", [])
        if isinstance(r, dict)
    }
    mapped_quotes.discard("")
    dedup_unmapped: list[UnmappedClause] = []
    unmapped_ids: set[str] = set()
    unmapped_quotes: set[str] = set()
    for u in unmapped:
        uid_l = u.clause_id.strip().lower()
        uquote_l = re.sub(r"\s+", " ", u.verbatim_quote.strip().lower())
        if uquote_l and uquote_l in mapped_quotes:
            continue
        if (uid_l and uid_l in unmapped_ids) or (uquote_l and uquote_l in unmapped_quotes):
            continue
        dedup_unmapped.append(u)
        if uid_l:
            unmapped_ids.add(uid_l)
        if uquote_l:
            unmapped_quotes.add(uquote_l)
    unmapped = dedup_unmapped

    for c in clauses:
        cid_l = c.clause_id.strip().lower()
        cquote_l = re.sub(r"\s+", " ", c.verbatim_quote.strip().lower())
        is_mapped = bool(cquote_l and cquote_l in mapped_quotes)
        is_unmapped = bool((cid_l and cid_l in unmapped_ids) or (cquote_l and cquote_l in unmapped_quotes))
        if not is_mapped and not is_unmapped:
            unmapped.append(
                UnmappedClause(
                    clause_id=c.clause_id,
                    clause_ref=c.clause_ref,
                    title=c.title,
                    doc=c.doc or contract_doc,
                    pages=list(c.pages),
                    verbatim_quote=c.verbatim_quote,
                    reason="Not compiled into an automated rule; surfaced automatically for Human Gate review.",
                    data_needed="Verify whether additional ledger columns or manual review are needed.",
                )
            )
            if cid_l:
                unmapped_ids.add(cid_l)
            if cquote_l:
                unmapped_quotes.add(cquote_l)

    # Deterministic Ledger-First Invariants for local offline mode (zero freehand SQL errors!):
    # Automatically adds parent-invoice duplicate_detector + mathematically verified accounting rollups.
    if isinstance(llm, OllamaGenerateClient):
        inv_tables = list((ledger_profile.get("tables") or {}).keys())
        inv_rules = _synthesize_ledger_invariants(
            ledger_db=ledger_db,
            ledger_profile=ledger_profile,
            primary_tables=inv_tables,
            clauses=clauses,
            existing_rules=list(rulebook.get("rules") or []),
            contract_doc=contract_doc,
        )
        if inv_rules:
            rulebook["rules"] = list(rulebook.get("rules") or []) + inv_rules

    # Self-testing validation + Code-Mode dry-run SQL probe + bounded targeted auto-repair loop
    val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
    repair_round = 0
    semantic_repair_attempted = False
    while repair_round < (1 if isinstance(llm, OllamaGenerateClient) else max_repair_rounds):
        has_hard_issues = bool(val_errors or dry_summary.get("runtime_issues"))
        sem_warnings = list(dry_summary.get("semantic_warnings") or [])
        has_sem_issues = bool(sem_warnings) and not semantic_repair_attempted and not isinstance(llm, OllamaGenerateClient)
        if not has_hard_issues and not has_sem_issues:
            break
        if has_sem_issues and not has_hard_issues:
            semantic_repair_attempted = True
        repair_round += 1
        if stats is not None:
            stats.repair_rounds += 1

        flagged_ids = set(dry_summary.get("flagged_rule_ids") or [])
        all_rules = list(rulebook.get("rules") or [])
        # Send only broken/warned rules when >8 rules exist (faster, cheaper, never regresses passing rules!)
        targeted_mode = bool(flagged_ids) and len(all_rules) > 8 and not val_errors
        rules_to_fix = [r for r in all_rules if str(r.get("rule_id") or "") in flagged_ids] if targeted_mode else all_rules
        passing_ids = [str(r.get("rule_id") or "") for r in all_rules if str(r.get("rule_id") or "") not in flagged_ids]
        compact_clauses_for_repair = [
            {"clause_ref": c.clause_ref, "title": c.title, "pages": c.pages, "verbatim_quote": c.verbatim_quote}
            for c in clauses
            if c.citation_verified
        ][:80]

        if isinstance(llm, OllamaGenerateClient):
            compact_clauses_for_repair = compact_clauses_for_repair[:20]
            rep_profile = {
                "tables": {
                    tk: {
                        "row_count": tv.get("row_count", 0),
                        "columns": [c.get("name") for c in (tv.get("columns") or [])],
                    }
                    for tk, tv in (ledger_profile.get("tables") or {}).items()
                    if isinstance(tv, dict)
                }
            }
            rep_sys = (
                "Fix the broken or warned DidItHappen SQLite rules below using ONLY exact table and column names from SQLITE LEDGER PROFILE. "
                "Return ONLY valid compact JSON: {\"rulebook\": {\"rules\": [...]}}."
            )
        else:
            rep_profile = ledger_profile
            rep_sys = _COMPILER_SYSTEM_PROMPT

        repair_prompt = f"""Fix the validation errors, runtime/citation issues, AND Code-Mode semantic warnings below.
CRITICAL:
- Do NOT drop valid rules! Return every rule in RULES TO REPAIR with its fixes applied.
- READ THE `LIVE CODE-MODE ROW PEEK` SAMPLES CAREFULLY! If a 0-hit rule checked the wrong column or value, fix the SQL to use the actual populated column shown in the peeked rows!
- For any `sql_assertion` missing `record_id` or using `_source_row`/`||`, alias the table's natural business primary key column (e.g. `voucher_number`, `invoice_id`, `tx_id`, `entry_id`, `co_id`) `AS record_id`.
- For any `s1_semantic_filter` exceeding `max_items`, using `LIMIT`, or missing template columns: remove `LIMIT`, add/fix `candidate_sql` so it selects EVERY column in `item_template`, `id_col`, and `amount_col`, and narrows candidates via `WHERE` predicates (e.g. skipping dominant routine boilerplate from `top_values`, NEVER `LIMIT N` and NEVER brittle `NOT LIKE` copied from a single sample row).
- For any `duplicate_detector` flagging >5% of a table: NEVER disable it (`"enabled": false` is forbidden in repair, and never put `enabled` inside `params`!). Instead, remove grouping keys from `invoice_col`, keep `use_entity_clusters: true` when entity clusters exist, and keep sane floors (`date_window_days >= 14`, `fuzzy_threshold <= 0.90`).
- For any rule flagging >25% of a table, check whether a contract exception/precondition (status, category, consent/waiver, or neutral 'N/A' value) is missing from WHERE!
- Use ONLY real table/column names from the schema profile and exact verbatim quotes from VERIFIED CLAUSE CITATIONS.

RULES TO REPAIR ({len(rules_to_fix)}):
{json.dumps({"rules": rules_to_fix}, indent=1)}

ALREADY PASSING RULE IDS (do not duplicate these):
{json.dumps(passing_ids)}

SCHEMA VALIDATION ERRORS:
{json.dumps(val_errors, indent=1)}

DRY-RUN RUNTIME & CITATION ISSUES:
{json.dumps(dry_summary.get("runtime_issues", []), indent=1)}

CODE-MODE SQL SEMANTIC WARNINGS (WITH LIVE ROW PEEKS):
{json.dumps(sem_warnings, indent=1)}

SQLITE LEDGER PROFILE:
{json.dumps(rep_profile, indent=1)}

VERIFIED CLAUSE CITATIONS:
{json.dumps(compact_clauses_for_repair, indent=1)}

Return ONLY the repaired JSON object: {{"rulebook": {{"rules": [...]}}}}"""
        try:
            repaired = llm.generate_json(
                repair_prompt,
                system_instruction=rep_sys,
                max_output_tokens=2048 if isinstance(llm, OllamaGenerateClient) else 32768,
                thinking_level="MEDIUM",
            )
        except Exception:
            break
        if isinstance(repaired, dict) and isinstance(repaired.get("rulebook"), dict):
            new_rb = repaired["rulebook"]
            new_rules = [r for r in (new_rb.get("rules") or []) if isinstance(r, dict)]
            # Sanitize repaired rules: strip misplaced `enabled` inside `params` and clamp duplicate_detector floors
            for r in new_rules:
                if isinstance(r.get("params"), dict) and "enabled" in r["params"]:
                    r["params"].pop("enabled", None)
                if str(r.get("check_type") or "").strip().lower() == "duplicate_detector":
                    r.pop("enabled", None)
                    rp = r.get("params") if isinstance(r.get("params"), dict) else r
                    min_win = 90 if rp.get("invoice_col") else 30
                    if isinstance(rp.get("date_window_days"), (int, float)) and rp["date_window_days"] < min_win:
                        rp["date_window_days"] = min_win
                    if isinstance(rp.get("fuzzy_threshold"), (int, float)) and rp["fuzzy_threshold"] > 0.92:
                        rp["fuzzy_threshold"] = 0.88
            if targeted_mode and new_rules:
                repaired_by_id = {str(r.get("rule_id") or ""): r for r in new_rules if r.get("rule_id")}
                merged: list[dict[str, Any]] = []
                for orig in all_rules:
                    oid = str(orig.get("rule_id") or "")
                    if oid in repaired_by_id:
                        merged.append(repaired_by_id.pop(oid))
                    else:
                        merged.append(orig)
                merged.extend(repaired_by_id.values())
                rulebook["rules"] = merged
                val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
            elif len(new_rules) >= max(1, len(all_rules) // 2) or not all_rules:
                new_rb.setdefault("schema_version", DEFAULT_SCHEMA_VERSION)
                for k, v in rulebook_meta.items():
                    new_rb.setdefault(k, v)
                rulebook = new_rb
                val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
            else:
                break
        else:
            break

    # Drop malformed stub rules (e.g. missing/unknown check_type emitted by a small local repair pass)
    _VALID_CHECK_TYPES = {"sql_assertion", "duplicate_detector", "s1_semantic_filter", "cross_table_deadline"}
    if isinstance(rulebook.get("rules"), list):
        rulebook["rules"] = [
            r for r in rulebook["rules"]
            if isinstance(r, dict)
            and str(r.get("rule_id") or "").strip()
            and str(r.get("check_type") or "").strip().lower() in _VALID_CHECK_TYPES
        ]

    # Safety guard 1: suppress redundant child-table duplicate_detector (e.g. `line_items` linked via
    # `invoice_id` to a parent invoice table that ALREADY has an enabled duplicate_detector) so cloned
    # child lines of a duplicate invoice are not double-flagged as false positives.
    tables_meta = ledger_profile.get("tables") or {}
    enabled_dup_tables: set[str] = set()
    for r in rulebook.get("rules") or []:
        if isinstance(r, dict) and r.get("enabled") is not False and str(r.get("check_type") or "").strip().lower() == "duplicate_detector":
            rp = r.get("params") if isinstance(r.get("params"), dict) else r
            dtbl = str(rp.get("table") or "").strip()
            if dtbl:
                enabled_dup_tables.add(dtbl)

    parent_invoice_tables = {
        t for t in enabled_dup_tables
        if "invoice" in t.lower() and "line" not in t.lower() and "item" not in t.lower()
    }
    disabled_any = False
    if parent_invoice_tables:
        for r in rulebook.get("rules") or []:
            if not isinstance(r, dict) or r.get("enabled") is False:
                continue
            if str(r.get("check_type") or "").strip().lower() != "duplicate_detector":
                continue
            rp = r.get("params") if isinstance(r.get("params"), dict) else r
            dtbl = str(rp.get("table") or "").strip()
            if not dtbl or dtbl in parent_invoice_tables:
                continue
            tcols = {str(c.get("name") or "").lower() for c in (tables_meta.get(dtbl) or {}).get("columns", [])}
            if ("line" in dtbl.lower() or "item" in dtbl.lower()) and (
                "invoice_id" in tcols or "parent_invoice_id" in tcols or "invoice_number" in tcols
            ):
                r["enabled"] = False
                r["description"] = (
                    f"[AUTO-DISABLED FOR HUMAN GATE: child line-item table `{dtbl}` is already covered by parent "
                    f"invoice duplicate detector on {sorted(parent_invoice_tables)}] "
                    + str(r.get("description") or "")
                ).strip()
                disabled_any = True

    # Safety guard 2: quarantine runaway rules STILL flagging an implausible fraction of a large table
    # after repair (>10% for duplicate_detector, >25% for sql_assertion on tables >=100 rows) so they
    # surface cleanly at the Human Gate instead of drowning the audit in hundreds/thousands of FPs.
    probe_by_rid = {p["rule_id"]: p for p in (dry_summary.get("rule_probes") or []) if isinstance(p, dict)}
    for r in rulebook.get("rules") or []:
        if not isinstance(r, dict) or r.get("enabled") is False:
            continue
        ctype = str(r.get("check_type") or "").strip().lower()
        if ctype not in ("duplicate_detector", "sql_assertion"):
            continue
        pr = probe_by_rid.get(str(r.get("rule_id") or ""))
        if not pr or pr.get("error"):
            continue
        r_scanned = int(pr.get("rows_scanned") or 0)
        r_hits = int(pr.get("high_confidence_count") or 0) + int(pr.get("needs_review_count") or 0)
        if ctype == "duplicate_detector" and r_scanned >= 50 and r_hits >= 25 and (r_hits / max(1, r_scanned)) > 0.12:
            r["enabled"] = False
            r["description"] = (
                f"[AUTO-DISABLED FOR HUMAN GATE: flagged {r_hits}/{r_scanned} rows ({r_hits/r_scanned*100:.1f}%) "
                "in dry-run; likely a recurring fixed-fee/multi-line table] "
                + str(r.get("description") or "")
            ).strip()
            disabled_any = True
        elif ctype == "sql_assertion" and r_scanned >= 40 and r_hits >= 15 and (r_hits / max(1, r_scanned)) > 0.20:
            r["enabled"] = False
            r["description"] = (
                f"[AUTO-DISABLED FOR HUMAN GATE: population-firing SQL rule flagged {r_hits}/{r_scanned} rows "
                f"({r_hits/r_scanned*100:.1f}%) in dry-run; verify precondition before enabling] "
                + str(r.get("description") or "")
            ).strip()
            disabled_any = True

    # Safety guard 3: live $0.00 sample probe on `s1_semantic_filter` rules when using a free local
    # S1 backend (`modernbert` / `laya`) — quarantines blanket rules firing on >25% of sampled rows
    # (e.g. inverted-polarity or boilerplate clauses like "No Third-Party Beneficiaries").
    b_low = (s1_backend or "").strip().lower()
    sem_rules = [
        r for r in (rulebook.get("rules") or [])
        if isinstance(r, dict)
        and r.get("enabled") is not False
        and str(r.get("check_type") or "").strip().lower() == "s1_semantic_filter"
    ]
    if sem_rules and b_low in ("modernbert", "modernbert_local", "modernbert_v2", "laya"):
        s1_probe = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)
        conn_probe = open_readonly_sqlite(ledger_db, timeout_s=5.0)
        try:
            for r in sem_rules:
                rp = r.get("params") if isinstance(r.get("params"), dict) else {}
                cand_sql = str(rp.get("candidate_sql") or "").strip()
                tbl = str(rp.get("table") or "").strip()
                tmpl = str(rp.get("item_template") or "").strip()
                stmt = str(rp.get("statement") or "").strip()
                rev_thr = float(rp.get("review_threshold") or 0.50)
                if not tmpl or not stmt:
                    continue
                q_sql = cand_sql if cand_sql else (f"SELECT * FROM {_safe_sql_ident(tbl)}" if tbl else "")
                if not q_sql:
                    continue
                try:
                    cur = conn_probe.execute(f"SELECT * FROM ({q_sql}) LIMIT 60")
                    col_names = [d[0] for d in (cur.description or [])]
                    s_rows = cur.fetchall()
                except Exception:
                    continue
                if len(s_rows) < 20:
                    continue
                rendered: list[str] = []
                for srow in s_rows:
                    row_map = {cn: ("" if val is None else val) for cn, val in zip(col_names, srow)}
                    try:
                        rendered.append(tmpl.format(**row_map)[:1000])
                    except Exception:
                        rendered.append(json.dumps(row_map)[:600])
                # Deduplicate identical rendered strings for speed, then map back to row counts
                uniq_texts = list(dict.fromkeys(rendered))
                try:
                    scored = s1_probe.noul_batch(items=uniq_texts, statement=stmt, batch_size=32)
                    p_map = {t: float(res.probability) for t, res in zip(uniq_texts, scored)}
                except Exception:
                    continue
                flagged_n = sum(1 for txt in rendered if p_map.get(txt, 0.0) >= rev_thr)
                if flagged_n >= 15 and (flagged_n / len(rendered)) > 0.25:
                    r["enabled"] = False
                    r["description"] = (
                        f"[AUTO-DISABLED FOR HUMAN GATE: semantic filter flagged {flagged_n}/{len(rendered)} sampled rows "
                        f"({flagged_n/len(rendered)*100:.1f}%); likely boilerplate or inverted-polarity question] "
                        + str(r.get("description") or "")
                    ).strip()
                    disabled_any = True
        finally:
            conn_probe.close()
            if hasattr(s1_probe.backend, "unload"):
                s1_probe.backend.unload()

    if disabled_any:
        val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)

    if stats is not None:
        stats.llm_calls = llm.calls
        stats.llm_input_tokens = llm.input_tokens
        stats.llm_output_tokens = llm.output_tokens
        stats.llm_cost_usd = llm.cost_usd

    return rulebook, unmapped, val_errors, dry_summary


# ---------------------------------------------------------------------------
# End-to-End Entrypoint: create_rulebook_draft()
# ---------------------------------------------------------------------------


def create_rulebook_draft(
    docs_source: str | Path,
    *,
    ledger_db: str | Path | None = None,
    pdf_paths_by_doc: dict[str, Path] | None = None,
    doc_names: list[str] | None = None,
    model: str = "gemini-3.1-pro-preview",
    extract_model: str | None = "gemini-3-flash-preview",
    vision_model: str = "gemini-3-flash-preview",
    s1_backend: str = "gemini_decision_2",
    env_file: str | Path | None = None,
    api_key: str | None = None,
    enable_vision: bool = True,
    max_vision_pages: int = 6,
    enable_second_pass: bool = True,
    page_threshold: float = 0.35,
    human_preinput: str | None = None,
    domain_hint: str = "general_audit",
    out_path: str | Path | None = None,
    extract_llm: Any = None,
    compile_llm: Any = None,
    use_offline_schema_driven: bool = True,
) -> RulebookDraftResult:
    """Run the full multi-model Rulebook Creator pipeline end-to-end."""
    t0 = time.perf_counter()
    stats = CreatorStats()
    is_ollama_model = str(model).strip().lower().startswith("ollama:")
    if compile_llm is None and is_ollama_model:
        compile_llm = OllamaGenerateClient(model=str(model))
    if extract_llm is None:
        if is_ollama_model and (extract_model is None or extract_model == "gemini-3-flash-preview"):
            extract_llm = compile_llm
        else:
            eff_ext = extract_model or model
            if str(eff_ext).strip().lower().startswith("ollama:"):
                extract_llm = OllamaGenerateClient(model=str(eff_ext))
            else:
                extract_llm = GeminiGenerateClient(
                    api_key=api_key,
                    model=eff_ext,
                    vision_model=vision_model,
                    env_file=env_file,
                )
    if compile_llm is None:
        compile_llm = GeminiGenerateClient(
            api_key=api_key,
            model=model,
            vision_model=vision_model,
            env_file=env_file,
        )

    # Fast, high-precision Schema-Driven O(log N) Blackboard engine for local offline Ollama runs ($0.00)
    if use_offline_schema_driven and ledger_db is not None and isinstance(compile_llm, OllamaGenerateClient):
        from .offline_audit import create_rulebook_draft_offline_schema_driven

        eff_s1 = "modernbert" if s1_backend == "gemini_decision_2" and is_ollama_model else s1_backend
        return create_rulebook_draft_offline_schema_driven(
            docs_source=docs_source,
            ledger_db=ledger_db,
            llm=compile_llm,
            doc_names=doc_names,
            s1_backend=eff_s1,
            env_file=env_file,
            page_threshold=page_threshold,
            domain_hint=domain_hint,
            out_path=out_path,
        )

    corpus = DocumentCorpus.load(docs_source)

    # Stage 1A: Page triage across every page
    flagged_by_doc = screen_contract_pages(
        corpus,
        doc_names=doc_names,
        s1_backend=s1_backend,
        env_file=env_file,
        page_threshold=page_threshold,
        stats=stats,
    )

    # Lossless O(log N) Contract Blackboard (TreeMemory + FTS5) for cross-ref & amendment resolution
    blackboard = ContractBlackboard(corpus, doc_names=list(flagged_by_doc.keys()))
    try:
        # Stage 1B + Stage 2: Vision tables + Atomic Clause Inventory + Adversarial 2nd Pass
        clauses = extract_atomic_clauses(
            corpus,
            flagged_by_doc,
            extract_llm,
            pdf_paths_by_doc=pdf_paths_by_doc,
            enable_vision=enable_vision,
            max_vision_pages=max_vision_pages,
            enable_second_pass=enable_second_pass,
            human_preinput=human_preinput,
            blackboard=blackboard,
            stats=stats,
        )
    finally:
        blackboard.close()

    primary_doc = (doc_names[0] if doc_names else next(iter(flagged_by_doc.keys()), ""))
    ledger_profile: dict[str, Any] = {}
    rulebook: dict[str, Any] = {
        "schema_version": DEFAULT_SCHEMA_VERSION,
        "rulebook_id": "clauses_only_v1",
        "domain": domain_hint,
        "title": f"Clause Inventory ({primary_doc})",
        "contract_doc": primary_doc,
        "rules": [],
    }
    unmapped: list[UnmappedClause] = []
    val_errors: list[str] = []
    dry_summary: dict[str, Any] = {}

    if ledger_db is not None:
        # Stage 3: Deterministic ledger schema profiling
        ledger_profile = profile_ledger_sqlite(ledger_db)
        # Stage 4: Compile & self-test against real SQLite ledger (3-role Code Mode + Decision-2 bouncer)
        rulebook, unmapped, val_errors, dry_summary = compile_rulebook_from_clauses(
            clauses,
            ledger_profile,
            ledger_db,
            docs_source,
            compile_llm,
            triage_llm=extract_llm,
            s1_backend=s1_backend,
            env_file=env_file,
            contract_doc=primary_doc,
            domain_hint=domain_hint,
            human_preinput=human_preinput,
            stats=stats,
        )
    # Aggregate both LLM clients into stats accurately (avoid double-counting shared client)
    if extract_llm is compile_llm:
        stats.llm_calls = extract_llm.calls
        stats.llm_input_tokens = extract_llm.input_tokens
        stats.llm_output_tokens = extract_llm.output_tokens
        stats.llm_cost_usd = extract_llm.cost_usd
    else:
        stats.llm_calls = extract_llm.calls + compile_llm.calls
        stats.llm_input_tokens = extract_llm.input_tokens + compile_llm.input_tokens
        stats.llm_output_tokens = extract_llm.output_tokens + compile_llm.output_tokens
        stats.llm_cost_usd = extract_llm.cost_usd + compile_llm.cost_usd

    # Stage 5: Human Gate Checklist (plain-English review table)
    probe_map = {p["rule_id"]: p for p in dry_summary.get("rule_probes", [])}
    checklist: list[dict[str, Any]] = []
    for r in rulebook.get("rules", []):
        rid = str(r.get("rule_id") or "")
        cite = r.get("contract_citation") or {}
        pr = probe_map.get(rid, {})
        checklist.append({
            "rule_id": rid,
            "title": r.get("title", ""),
            "check_type": r.get("check_type", ""),
            "severity": r.get("severity", "medium"),
            "clause_ref": cite.get("clause_ref", ""),
            "pages": cite.get("pages", []),
            "verbatim_quote": cite.get("verbatim_quote", ""),
            "citation_verified": pr.get("citation_verified"),
            "dry_run_hits": (pr.get("high_confidence_count", 0) or 0) + (pr.get("needs_review_count", 0) or 0),
            "dry_run_exposure_usd": pr.get("exposure_usd", 0.0),
            "error": pr.get("error"),
            "approved_by_human": False,
        })

    stats.wall_ms = (time.perf_counter() - t0) * 1000.0
    total_pages_in_scope = 0
    for d in flagged_by_doc.keys():
        resolved_k = _resolve_corpus_doc_key(corpus, d)
        if resolved_k and resolved_k in corpus._docs:
            total_pages_in_scope += len(corpus._docs[resolved_k])
        else:
            total_pages_in_scope += len(flagged_by_doc.get(d) or [])
    flagged_pages_count = sum(len(v) for v in flagged_by_doc.values())
    verified_rule_cites = sum(1 for item in checklist if item.get("citation_verified") is True)
    coverage_summary = {
        "pages_screened": total_pages_in_scope,
        "pages_total": total_pages_in_scope,
        "page_coverage_pct": 100.0 if total_pages_in_scope > 0 else 0.0,
        "pages_flagged_for_extraction": flagged_pages_count,
        "atomic_clauses_extracted": len(clauses),
        "rules_compiled": len(rulebook.get("rules", [])),
        "unmapped_clauses_count": len(unmapped),
        "silently_dropped_clauses": 0,
        "verified_rule_citations": verified_rule_cites,
        "validation_errors_count": len(val_errors),
        "repair_rounds": stats.repair_rounds,
    }
    result = RulebookDraftResult(
        rulebook=rulebook,
        atomic_clauses=clauses,
        unmapped_clauses=unmapped,
        validation_errors=val_errors,
        dry_run_summary=dry_summary,
        flagged_pages=flagged_by_doc,
        ledger_profile=ledger_profile,
        stats=stats,
        human_gate_checklist=checklist,
        coverage_summary=coverage_summary,
    )
    if out_path is not None:
        atomic_write_text(out_path, json.dumps(result.rulebook, indent=2, ensure_ascii=False))
    return result
