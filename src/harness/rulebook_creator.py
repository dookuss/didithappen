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
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import time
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
    System1Client,
)

GEMINI_API_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})

# Approximate pricing ($ per 1M tokens) for transparent cost accounting
_GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3-flash-preview": (0.50, 3.00),
}

# 5 completely domain-general orthogonal page-screening signals (Stage 1A)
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
        return System1Client(GeminiDecision2Backend(api_key=api_key))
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

        # Multi-page long document: batch-screen every page against all 5 signals
        page_nums = [pno for pno, _ in sorted_pages]
        page_texts = [f"[Page {pno}]\n{(txt or '')[:4000]}" for pno, txt in sorted_pages]
        per_page_signals: dict[int, dict[str, float]] = {pno: {} for pno in page_nums}

        for sig_name, sig_stmt in PAGE_TRIAGE_SIGNALS:
            try:
                results = s1.noul_batch(
                    items=page_texts,
                    statement=sig_stmt,
                    batch_size=32,
                )
                for pno, res in zip(page_nums, results):
                    per_page_signals[pno][sig_name] = round(float(res.probability), 4)
            except Exception:
                # Fail open on page screening so we don't silently drop pages
                for pno in page_nums:
                    per_page_signals[pno][sig_name] = 0.5

        if stats is not None:
            stats.s1_page_calls += s1.stats.calls
            in_tok = int(getattr(s1.stats, "input_tokens", 0) or 0)
            stats.s1_input_tokens += in_tok
            stats.s1_cost_usd += (in_tok / 1_000_000.0) * 0.10

        flagged: list[dict[str, Any]] = []
        for pno, txt in sorted_pages:
            sigs = per_page_signals[pno]
            max_s = max(sigs.values()) if sigs else 0.0
            # Always keep page 1-2 (summary/definitions) and any page >= threshold
            if pno <= 2 or max_s >= page_threshold:
                flagged.append({
                    "page": pno,
                    "max_score": max_s,
                    "signals": sigs,
                    "needs_vision": (
                        _is_visually_tabular_or_sparse(txt)
                        or sigs.get("amendment_or_table", 0.0) >= 0.75
                    ),
                })
        flagged_by_doc[doc_name] = flagged

    return flagged_by_doc


# ---------------------------------------------------------------------------
# Stage 2: Atomic Clause Inventory + Adversarial Second Pass
# ---------------------------------------------------------------------------


_EXTRACT_SYSTEM_PROMPT = """You are an expert forensic contract and compliance analyst.
Extract EVERY concrete, enforceable obligation, numeric cap, fee/rate rule, exclusion,
prohibition, deadline, notice window, renewal/expiration rule, audit right, insurance
requirement, approval precondition, liability cap/carve-out, restriction (non-compete,
exclusivity, anti-assignment, change-of-control, MFN, volume restriction), or amendment
override present in the provided contract pages.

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
    llm: GeminiGenerateClient,
    *,
    pdf_paths_by_doc: dict[str, Path] | None = None,
    enable_vision: bool = True,
    max_vision_pages: int = 6,
    enable_second_pass: bool = True,
    human_preinput: str | None = None,
    stats: CreatorStats | None = None,
) -> list[AtomicClause]:
    """Extract exhaustive verified AtomicClauses from screened contract pages."""
    all_clauses: list[AtomicClause] = []
    vision_used = 0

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
            txt = pages_map.get(pno, "")
            if (
                enable_vision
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

        chunks = _chunk_pages(doc_name, prepared_pages, max_chars=26_000)
        doc_clauses: list[AtomicClause] = []

        # Pass 1: Exhaustive chunk-by-chunk extraction
        pre_block = (
            f"\nOptional Human Pre-Input (areas of special concern):\n{human_preinput.strip()}\n"
            if human_preinput and human_preinput.strip()
            else ""
        )
        for ci, chunk in enumerate(chunks, start=1):
            joined = "\n\n".join(f"=== PAGE {pno} ===\n{txt}" for pno, txt in chunk)
            prompt = f"""Document: {doc_name} (Chunk {ci}/{len(chunks)})
{pre_block}
Extract EVERY enforceable obligation, cap, percentage, threshold, exclusion, deadline,
notice period, renewal/expiration term, audit right, insurance requirement, approval rule,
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
            parsed = llm.generate_json(prompt, system_instruction=_EXTRACT_SYSTEM_PROMPT, thinking_level="LOW")
            items = parsed.get("clauses", []) if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
            for raw in items:
                if isinstance(raw, dict):
                    doc_clauses.append(_verify_and_hydrate_clause(raw, doc_name, corpus, "pass1"))

        doc_clauses = _dedupe_clauses(doc_clauses)

        # Pass 2: Adversarial coverage check — hunt specifically for missed obligations
        if enable_second_pass and prepared_pages:
            # Summarize what Pass 1 already extracted
            already = [
                {"clause_ref": c.clause_ref, "title": c.title, "pages": c.pages, "type": c.obligation_type}
                for c in doc_clauses
            ]
            # Focus Pass 2 on chunks (or whole doc if <= 3 chunks)
            for ci, chunk in enumerate(chunks, start=1):
                joined = "\n\n".join(f"=== PAGE {pno} ===\n{txt}" for pno, txt in chunk)
                p2_prompt = f"""Document: {doc_name} (Adversarial Miss-Check Chunk {ci}/{len(chunks)})

Already extracted clauses:
{json.dumps(already, indent=1)}

Review the pages below carefully. List ONLY concrete enforceable clauses that were MISSED
above — especially buried numeric caps, percentage limits, exclusions/carve-outs, notice
windows, renewal/expiration dates, warranty durations, audit rights, insurance limits,
liability caps/uncapped carve-outs, anti-assignment, change-of-control, exclusivity,
non-compete, non-solicit, MFN, volume/minimum commitments, liquidated damages, or
amendment overrides.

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
                for raw in missed:
                    if isinstance(raw, dict):
                        doc_clauses.append(_verify_and_hydrate_clause(raw, doc_name, corpus, "pass2_adversarial"))

        all_clauses.extend(_dedupe_clauses(doc_clauses))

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


_COMPILER_SYSTEM_PROMPT = """You are a senior forensic SQL and audit rulebook compiler.
Given:
1. A list of verified Atomic Clauses extracted from governing contract PDFs.
2. The exact read-only SQLite schema profile (table names, columns, exact distinct enum values, ranges, and sample rows).

Your job:
1. For EVERY Atomic Clause that CAN be tested against the profiled tables, emit a valid rule in `rules` using ONLY the 4 supported `check_type` primitives:
   - `sql_assertion`: params = {source_table, sql, formula_template, summary_template}.
     The `sql` MUST be a read-only SELECT (or WITH ... SELECT) returning columns `record_id` and `overcharge_usd` (or `0.0 AS overcharge_usd` for non-financial compliance rules) plus any columns referenced in `formula_template`/`summary_template` and `_source_file`, `_source_row` if those columns exist on the table.
   - `duplicate_detector`: params = {table, id_col, vendor_col, amount_col, date_col, invoice_col, description_col, use_entity_clusters, amount_tolerance_usd, date_window_days, fuzzy_threshold, high_threshold, min_amount_usd}.
     Only include columns that actually exist in `table` (set absent optional cols to null).
   - `cross_table_deadline`: params = {left_table, right_table, left_join_col, right_join_col, left_date_col, right_date_col, max_days, id_col, exposure_col, direction ("left_after_right" or "right_after_left"), aggregate_right ("min"|"max"|"all"), flag_missing_date}.
   - `s1_semantic_filter`: params = {table, id_col, amount_col (optional), candidate_sql (optional SELECT narrowing candidates to <=500 rows when possible), item_template, statement (clear yes/no question for calibrated System-1 noul), high_threshold (e.g. 0.85), review_threshold (e.g. 0.45), batch_size (32), summary_template}.
     ALWAYS use exact column names from the schema profile and exact `distinct_values` casing in WHERE clauses!
2. For EVERY Atomic Clause that CANNOT be tested because no matching table/columns exist in the ledger (e.g., insurance COI, NDA registry, or governance restriction not present in the SQLite schema), put it in `unmapped_clauses` with a clear explanation of what data would be needed. NEVER silently drop a clause and NEVER fabricate non-existent columns!
3. Copy `contract_citation` (`doc`, `pages`, `clause_ref`, `verbatim_quote`) verbatim from the Atomic Clause.
Return ONLY valid JSON."""


def _dry_run_probe(
    rulebook: dict[str, Any],
    ledger_db: str | Path,
    docs_source: str | Path,
) -> tuple[list[str], dict[str, Any]]:
    """Validate schema + run dry_run audit (0 S1 spend) to catch SQL/citation/runtime bugs."""
    val_errors = validate_rulebook(rulebook, ledger_db=ledger_db)
    report = run_rulebook_audit(
        rulebook,
        ledger_db=ledger_db,
        docs_path=docs_source,
        s1_backend="heuristic",
        dry_run=True,
    )
    rule_probes: list[dict[str, Any]] = []
    runtime_issues: list[str] = []
    for rs in report.rule_summaries:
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
        if not rs.citation_verified:
            runtime_issues.append(
                f"Rule {rs.rule_id} citation failed verification ({rs.citation_status}): {rs.citation_warning}"
            )
    return val_errors, {
        "failed_rules_count": report.failed_rules_count,
        "total_rules": len(report.rule_summaries),
        "verified_citations": report.verified_citations_count,
        "runtime_issues": runtime_issues,
        "rule_probes": rule_probes,
    }


def compile_rulebook_from_clauses(
    clauses: list[AtomicClause],
    ledger_profile: dict[str, Any],
    ledger_db: str | Path,
    docs_source: str | Path,
    llm: GeminiGenerateClient,
    *,
    contract_doc: str = "",
    domain_hint: str = "general_audit",
    human_preinput: str | None = None,
    max_repair_rounds: int = 2,
    stats: CreatorStats | None = None,
) -> tuple[dict[str, Any], list[UnmappedClause], list[str], dict[str, Any]]:
    """Compile AtomicClauses + LedgerProfile into a validated, self-tested rulebook."""
    # Only pass verified clauses (or clearly mark unverified ones)
    clause_dicts = [c.to_dict() for c in clauses]
    pre_block = (
        f"\nHuman Pre-Input / Audit Focus:\n{human_preinput.strip()}\n"
        if human_preinput and human_preinput.strip()
        else ""
    )

    compile_prompt = f"""Compile a DidItHappen declarative `rulebook.json` (schema_version "1.0")
from the extracted contract clauses and SQLite ledger profile below.
{pre_block}
Governing contract_doc: {contract_doc}
Domain label: {domain_hint}

ATOMIC CLAUSES ({len(clause_dicts)}):
{json.dumps(clause_dicts, indent=1)}

SQLITE LEDGER PROFILE:
{json.dumps(ledger_profile, indent=1)}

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

    parsed = llm.generate_json(compile_prompt, system_instruction=_COMPILER_SYSTEM_PROMPT, max_output_tokens=32768, thinking_level="MEDIUM")
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Compiler returned non-object JSON: {type(parsed).__name__}")

    rulebook = parsed.get("rulebook") if isinstance(parsed.get("rulebook"), dict) else {}
    rulebook.setdefault("schema_version", DEFAULT_SCHEMA_VERSION)
    rulebook.setdefault("rulebook_id", "auto_generated_v1")
    rulebook.setdefault("domain", domain_hint)
    rulebook.setdefault("title", f"Draft Audit Rulebook ({contract_doc or domain_hint})")
    rulebook.setdefault("contract_doc", contract_doc)
    rulebook.setdefault("rules", [])

    unmapped_raw = parsed.get("unmapped_clauses") if isinstance(parsed.get("unmapped_clauses"), list) else []
    unmapped = [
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
        for u in unmapped_raw
        if isinstance(u, dict)
    ]

    # 100% Clause Partition Guarantee: ensure every extracted AtomicClause is explicitly
    # represented in either compiled_rules (by clause_ref/verbatim_quote overlap) or unmapped_clauses
    # so zero extracted obligations are ever silently dropped.
    mapped_refs = {
        str((r.get("contract_citation") or {}).get("clause_ref") or "").strip().lower()
        for r in rulebook.get("rules", [])
        if isinstance(r, dict)
    }
    mapped_quotes = {
        re.sub(r"\s+", " ", str((r.get("contract_citation") or {}).get("verbatim_quote") or "").strip().lower())
        for r in rulebook.get("rules", [])
        if isinstance(r, dict)
    }
    unmapped_ids = {u.clause_id.strip().lower() for u in unmapped if u.clause_id}
    unmapped_refs = {u.clause_ref.strip().lower() for u in unmapped if u.clause_ref}
    for c in clauses:
        cid_l = c.clause_id.strip().lower()
        cref_l = c.clause_ref.strip().lower()
        cquote_l = re.sub(r"\s+", " ", c.verbatim_quote.strip().lower())
        is_mapped = (cref_l and cref_l in mapped_refs) or (cquote_l and cquote_l in mapped_quotes)
        is_unmapped = (cid_l and cid_l in unmapped_ids) or (cref_l and cref_l in unmapped_refs)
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
            if cref_l:
                unmapped_refs.add(cref_l)

    # Self-testing validation + dry-run + bounded auto-repair loop
    val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
    repair_round = 0
    while (val_errors or dry_summary.get("runtime_issues")) and repair_round < max_repair_rounds:
        repair_round += 1
        if stats is not None:
            stats.repair_rounds += 1
        repair_prompt = f"""Fix ONLY the validation errors and runtime/citation issues below in this rulebook.
Do NOT drop valid rules. Use ONLY real table/column names from the schema profile and exact verbatim quotes from the Atomic Clauses.

CURRENT RULEBOOK:
{json.dumps(rulebook, indent=1)}

SCHEMA VALIDATION ERRORS:
{json.dumps(val_errors, indent=1)}

DRY-RUN RUNTIME & CITATION ISSUES:
{json.dumps(dry_summary.get("runtime_issues", []), indent=1)}

SQLITE LEDGER PROFILE:
{json.dumps(ledger_profile, indent=1)}

ATOMIC CLAUSES (for exact verified quotes/pages):
{json.dumps(clause_dicts, indent=1)}

Return ONLY the repaired JSON object: {{"rulebook": {{...}}}}"""
        repaired = llm.generate_json(repair_prompt, system_instruction=_COMPILER_SYSTEM_PROMPT, max_output_tokens=32768, thinking_level="MEDIUM")
        if isinstance(repaired, dict) and isinstance(repaired.get("rulebook"), dict):
            rulebook = repaired["rulebook"]
            rulebook.setdefault("schema_version", DEFAULT_SCHEMA_VERSION)
            val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
        else:
            break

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
) -> RulebookDraftResult:
    """Run the full multi-model Rulebook Creator pipeline end-to-end."""
    t0 = time.perf_counter()
    stats = CreatorStats()
    corpus = DocumentCorpus.load(docs_source)
    if extract_llm is None:
        extract_llm = GeminiGenerateClient(
            api_key=api_key,
            model=extract_model or model,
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

    # Stage 1A: Page triage across every page
    flagged_by_doc = screen_contract_pages(
        corpus,
        doc_names=doc_names,
        s1_backend=s1_backend,
        env_file=env_file,
        page_threshold=page_threshold,
        stats=stats,
    )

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
        stats=stats,
    )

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
        # Stage 4: Compile & self-test against real SQLite ledger
        rulebook, unmapped, val_errors, dry_summary = compile_rulebook_from_clauses(
            clauses,
            ledger_profile,
            ledger_db,
            docs_source,
            compile_llm,
            contract_doc=primary_doc,
            domain_hint=domain_hint,
            human_preinput=human_preinput,
            stats=stats,
        )
    # Aggregate both LLM clients into stats accurately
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
