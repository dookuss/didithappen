"""Zero-dependency stdlib Python MCP stdio JSON-RPC 2.0 Server for DidItHappen.

Exposes DidItHappen / Local System-1 Harness directly to Antigravity (or any MCP
stdio client) over JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`):

Tools exposed:
1. `s1_classify_batch`         - DidItHappen bulk System 1 classification or Noul scoring over lists or SQLite columns
2. `s1_safety_check`           - DidItHappen Hard-Wall + System 1 bash command safety risk check
3. `contract_search`           - DidItHappen FTS5 + System 1 reranked search over any 1-indexed contract_pages.json
4. `contract_read_page`        - DidItHappen exact verbatim 1-indexed page quote retrieval
5. `bigacr_audit_workspace`    - DidItHappen construction GMP forensic audit engine (backward-compatible BigACR name)
6. `ingest_messy_folder`       - DidItHappen messy-folder ingester -> SQLite Ledger + FTS5 Document Tree + Data Quality X-Ray
7. `run_rulebook_audit_packet` - DidItHappen declarative rulebook audit + verified citations + clickable offline Proof Packet
8. `validate_rulebook`         - DidItHappen rulebook schema, SQL safety, and optional ledger column validator

Security controls:
- Backend URLs (`HARNESS_S1_URL`), env files (`HARNESS_ENV_FILE`), and fail-closed safety behavior
  are strictly controlled by server environment variables (never agent-controllable tool parameters).
- When `HARNESS_MCP_ROOTS` is set (colon-separated roots), all file/directory arguments are confined
  to the allowlisted roots via `validate_allowed_root`.

Run via:
    PYTHONPATH=src python3 -m harness.mcp_server
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, BinaryIO

from ._util import load_env_file_if_unset, parse_allowed_roots_env, validate_allowed_root
from .bigacr_engine import collect_page_proofs, run_bigacr_audit
from .ingest import ingest_folder
from .proof_packet import render_proof_packet
from .rulebook import run_rulebook_audit, validate_rulebook
from .rulebook_creator import create_rulebook_draft
from .s1_cli import classify_sqlite_column, score_sqlite_noul
from .system1 import System1Client
from .tree_memory import TreeMemory


SERVER_NAME = "local-system1-harness"
SERVER_VERSION = "0.2.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"
MAX_MCP_MESSAGE_BYTES = 64 * 1024 * 1024  # 64 MiB

# Agent-controllable parameters forbidden for S-H3 SSRF / credential-exfil / fail-open protection
_FORBIDDEN_AGENT_PARAMS: frozenset[str] = frozenset({"s1_url", "laya_url", "env_file", "fail_open"})


class UnknownToolError(LookupError):
    """Raised exclusively when an MCP `tools/call` references an unregistered tool name."""


class _FramedParseError(Exception):
    """Parse error preserving the detected stdio framing mode ('lsp' or 'jsonl')."""

    def __init__(self, message: str, framing: str) -> None:
        super().__init__(message)
        self.framing = framing


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "s1_classify_batch",
        "description": (
            "DidItHappen bulk System 1 discrete classification or binary Noul probability "
            "scoring over either an in-memory list of text items OR a SQLite table column."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["choice", "noul"],
                    "description": "Scoring mode: 'choice' (requires choices) or 'noul' (requires statement). Auto-inferred if omitted.",
                },
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "In-memory list of strings to score (use either items OR db_path/table).",
                },
                "db_path": {
                    "type": "string",
                    "description": "Path to SQLite database for bulk column scoring.",
                },
                "table": {"type": "string", "description": "SQLite table name."},
                "id_col": {"type": "string", "description": "Primary key column (default: 'rowid')."},
                "text_col": {
                    "type": "string",
                    "description": "Single or comma-separated SQLite text column(s) to score.",
                },
                "text_cols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of SQLite text column(s) to score.",
                },
                "out_col": {"type": "string", "description": "Destination SQLite column to create/update."},
                "prob_col": {"type": "string", "description": "Optional confidence column for SQLite choice mode."},
                "where": {"type": "string", "description": "Optional SQL WHERE clause."},
                "limit": {"type": "integer", "description": "Optional row limit for SQLite mode."},
                "read_only": {
                    "type": "boolean",
                    "description": "If true, open SQLite DB read-only and emit scores without modifying the DB.",
                },
                "question": {"type": "string", "description": "Classification question (choice mode)."},
                "choices": {
                    "oneOf": [
                        {"type": "array", "items": {"type": "string"}},
                        {"type": "object", "additionalProperties": {"type": "string"}},
                    ],
                    "description": "Choice labels list or {label: description} map (choice mode).",
                },
                "statement": {"type": "string", "description": "Binary true/false statement (noul mode)."},
                "batch_size": {"type": "integer", "description": "Batch size (default: 32)."},
                "backend": {
                    "type": "string",
                    "description": "System 1 backend: laya|gemini_decision_2|heuristic (default: HARNESS_S1_BACKEND or laya).",
                },
            },
            "required": [],
        },
    },
    {
        "name": "s1_safety_check",
        "description": (
            "DidItHappen two-stage deterministic Hard-Wall + System 1 fail-closed safety risk check "
            "for a shell/bash command."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to evaluate for safety risk."},
                "threshold": {
                    "type": "number",
                    "description": "Risk probability block threshold in [0, 1] (default: 0.72).",
                },
                "backend": {
                    "type": "string",
                    "description": "System 1 backend: laya|gemini_decision_2|heuristic (default: HARNESS_S1_BACKEND or laya).",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "contract_search",
        "description": (
            "DidItHappen full-text SQLite FTS5 + optional System 1 reranked search over any "
            "1-indexed contract_pages.json / documents_pages.json file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pages_path": {"type": "string", "description": "Path to 1-indexed contract_pages.json."},
                "query": {"type": "string", "description": "Clause, keyword, or question to search."},
                "limit": {"type": "integer", "description": "Maximum hits to return (default: 6)."},
                "s1_rerank": {
                    "type": "boolean",
                    "description": "Rerank FTS5 hits using System 1 (default: true; falls back cleanly to BM25 if unavailable).",
                },
                "backend": {"type": "string", "description": "System 1 backend (default: HARNESS_S1_BACKEND or laya)."},
            },
            "required": ["pages_path", "query"],
        },
    },
    {
        "name": "contract_read_page",
        "description": (
            "DidItHappen exact verbatim 1-indexed page text, printed page number, and section headings "
            "retrieval from any contract_pages.json / documents_pages.json file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pages_path": {"type": "string", "description": "Path to 1-indexed contract_pages.json."},
                "page_number": {"type": "integer", "description": "1-indexed PDF page number to retrieve verbatim."},
                "start_line": {"type": "integer", "description": "Optional 1-indexed start line (default: 1)."},
                "max_lines": {"type": "integer", "description": "Optional max lines (default: 1000)."},
            },
            "required": ["pages_path", "page_number"],
        },
    },
    {
        "name": "bigacr_audit_workspace",
        "description": (
            "DidItHappen Construction GMP (BigACR) forensic audit engine: deterministic Code Mode + "
            "O(log N) Tree Memory + System 1 triage over a workspace (contract_pages.json + "
            "audit_ledger.sqlite), returning top flagged exceptions with exact 1-indexed page proofs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "workspace_dir": {
                    "type": "string",
                    "description": "Path to audit workspace directory containing contract_pages.json and audit_ledger.sqlite.",
                },
                "out_path": {
                    "type": "string",
                    "description": "Optional output path to save full findings.json.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of highest-dollar flagged exceptions to return with verbatim page proofs (default: 15).",
                },
                "include_all_findings": {
                    "type": "boolean",
                    "description": "If true, include the complete findings array in the response (default: false).",
                },
                "laya_model": {"type": "string", "description": "Pinned Laya model name (default: english)."},
                "backend": {"type": "string", "description": "System 1 backend: laya|gemini_decision_2|heuristic (default: HARNESS_S1_BACKEND or laya)."},
                "batch_size": {"type": "integer", "description": "System 1 batch size (default: 8)."},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "ingest_messy_folder",
        "description": (
            "DidItHappen Universal Messy-Folder Ingester: convert any folder of PDFs (text or scanned with OCR), "
            "multi-sheet XLSX, CSV/TSV, DOCX, JSON, and TXT/MD files into a clean SQLite ledger "
            "(ingested_ledger.sqlite), 1-indexed FTS5 document store (documents.sqlite + documents_pages.json), "
            "and Data Quality X-Ray manifest (ingest_manifest.json)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_dir": {
                    "type": "string",
                    "description": "Path to messy source folder containing tabular and/or document files.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Destination directory for ingested_ledger.sqlite, documents.sqlite, documents_pages.json, and ingest_manifest.json.",
                },
                "ocr_scanned_pdfs": {
                    "type": "boolean",
                    "description": "Enable automatic pdftoppm + tesseract OCR fallback on scanned PDF pages (default: true).",
                },
            },
            "required": ["input_dir", "output_dir"],
        },
    },
    {
        "name": "run_rulebook_audit_packet",
        "description": (
            "DidItHappen Declarative Rulebook Audit Engine: run a JSON/YAML audit rulebook over any SQLite ledger "
            "+ indexed document corpus (with anti-hallucination citation verification and 3-bucket calibrated System-1 "
            "triage), then render a clickable offline Proof Packet (proof_packet.html + audit_export.csv + audit_report.json)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rulebook_path": {
                    "type": "string",
                    "description": "Path to declarative audit rulebook (.json, .yaml, or .yml).",
                },
                "ledger_db": {
                    "type": "string",
                    "description": "Path to SQLite ledger database (e.g. ingested_ledger.sqlite).",
                },
                "docs_path": {
                    "type": "string",
                    "description": "Optional path to documents.sqlite, documents_pages.json, contract_pages.json, or directory containing them.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Destination directory for proof_packet.html, audit_export.csv, and audit_report.json.",
                },
                "backend": {
                    "type": "string",
                    "description": "System 1 backend: gemini_decision_2|laya|heuristic (default: HARNESS_S1_BACKEND or gemini_decision_2).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top flagged exceptions to return inline (default: 15).",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "If true, validate SQL/citations and estimate S1 cost with 0 S1 API calls (default: false).",
                },
                "max_cost_usd": {
                    "type": "number",
                    "description": "Optional global System-1 USD spend budget cap.",
                },
            },
            "required": ["rulebook_path", "ledger_db", "output_dir"],
        },
    },
    {
        "name": "validate_rulebook",
        "description": (
            "DidItHappen Rulebook Validator: validate a declarative JSON/YAML audit rulebook for schema version, "
            "unknown keys, valid check_types, read-only SQL safety, and optional SQLite ledger table/column existence."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "rulebook_path": {
                    "type": "string",
                    "description": "Path to declarative audit rulebook (.json, .yaml, or .yml).",
                },
                "ledger_db": {
                    "type": "string",
                    "description": "Optional path to SQLite ledger database to verify table and column existence.",
                },
            },
            "required": ["rulebook_path"],
        },
    },
    {
        "name": "create_rulebook",
        "description": (
            "DidItHappen Autonomous Rulebook Creator: exhaustively screen every page of an ingested contract PDF, "
            "extract atomic obligations with verbatim PDF citations (2-pass adversarial hunt), profile the SQLite ledger, "
            "compile self-tested executable rules + explicit unmapped_clauses (100% partition, zero silent drops), "
            "and return a Human Gate approval checklist."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "docs_source": {
                    "type": "string",
                    "description": "Path to ingested documents.sqlite or documents_pages.json / contract_pages.json.",
                },
                "ledger_db": {
                    "type": "string",
                    "description": "Optional path to ingested_ledger.sqlite to profile and compile self-tested SQL/S1 rules.",
                },
                "out_path": {
                    "type": "string",
                    "description": "Output path to write the compiled draft rulebook.json.",
                },
                "doc_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of document names inside docs_source to treat as governing contracts.",
                },
                "domain_hint": {
                    "type": "string",
                    "description": "Optional domain label (default: general_audit).",
                },
                "human_preinput": {
                    "type": "string",
                    "description": "Optional human guidance or priority risk areas before compiling.",
                },
                "backend": {
                    "type": "string",
                    "description": "Stage 1A page screening backend: gemini_decision_2|laya|heuristic (default: server env or gemini_decision_2).",
                },
                "enable_vision": {
                    "type": "boolean",
                    "description": "Enable optional Vision table transcription on dense PDF pages (default: true).",
                },
                "enable_second_pass": {
                    "type": "boolean",
                    "description": "Enable adversarial 2nd-pass missed-clause hunt (default: true).",
                },
            },
            "required": ["docs_source", "out_path"],
        },
    },
]


class LocalHarnessMCPServer:
    """In-process & stdio JSON-RPC 2.0 MCP server for DidItHappen / Local System-1 Harness."""

    def __init__(self, allowed_roots: list[Path] | None = None) -> None:
        self._page_cache: dict[tuple[str, int], TreeMemory] = {}
        self._explicit_allowed_roots = [Path(r).expanduser().resolve() for r in allowed_roots] if allowed_roots is not None else None

    def _get_allowed_roots(self) -> list[Path] | None:
        if self._explicit_allowed_roots is not None:
            return self._explicit_allowed_roots
        return parse_allowed_roots_env("HARNESS_MCP_ROOTS")

    def _check_path(self, raw_path: str | Path) -> Path:
        return validate_allowed_root(raw_path, self._get_allowed_roots())

    @staticmethod
    def _reject_forbidden_args(args: dict[str, Any]) -> None:
        bad = sorted(k for k in _FORBIDDEN_AGENT_PARAMS if k in args)
        if bad:
            raise ValueError(
                f"Agent-controlled parameter(s) {bad} are forbidden for security reasons; "
                "configure backend URLs and env files strictly via server environment variables."
            )

    @staticmethod
    def _server_s1_url(backend: str) -> str | None:
        bname = (backend or "").strip().lower()
        if bname == "laya":
            return os.environ.get("HARNESS_S1_URL") or None
        return None

    @staticmethod
    def _server_env_file() -> str | None:
        raw = os.environ.get("HARNESS_ENV_FILE", "").strip()
        return raw or None

    def close(self) -> None:
        for mem in self._page_cache.values():
            try:
                mem.close()
            except Exception:
                pass
        self._page_cache.clear()

    def _get_indexed_contract(self, pages_path: str) -> TreeMemory:
        p = self._check_path(pages_path)
        if not p.exists():
            raise FileNotFoundError(f"contract_pages.json not found: {p}")
        key = (str(p), p.stat().st_mtime_ns)
        cached = self._page_cache.get(key)
        if cached is not None:
            return cached
        # Evict stale entries for same path
        for old_key in [k for k in self._page_cache if k[0] == str(p)]:
            try:
                self._page_cache.pop(old_key).close()
            except Exception:
                pass
        mem = TreeMemory(":memory:")
        mem.index_pages_json(p)
        self._page_cache[key] = mem
        return mem

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _tool_s1_classify_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = self._server_s1_url(backend)
        batch_size = max(1, int(args.get("batch_size") or 32))
        mode = str(args.get("mode") or "").strip().lower()
        choices = args.get("choices")
        statement = args.get("statement")
        read_only = bool(args.get("read_only", False))
        if not mode:
            mode = "choice" if choices is not None else "noul"

        if args.get("db_path"):
            db_path = str(self._check_path(str(args["db_path"])))
            table = str(args.get("table") or "")
            out_col = str(args.get("out_col") or "") or None
            id_col = str(args.get("id_col") or "rowid")
            raw_cols = args.get("text_cols")
            if isinstance(raw_cols, list) and raw_cols:
                text_cols = [str(c).strip() for c in raw_cols if str(c).strip()]
            else:
                text_cols = [c.strip() for c in str(args.get("text_col") or "").split(",") if c.strip()]
            if not table or not text_cols or (not read_only and not out_col):
                raise ValueError("SQLite mode requires db_path, table, text_col(s), and out_col (unless read_only=true).")

            if mode == "choice":
                if not choices:
                    raise ValueError("choice mode requires 'choices'.")
                question = str(args.get("question") or f"Classify this {table} record.")
                res = classify_sqlite_column(
                    db_path=db_path,
                    table=table,
                    id_col=id_col,
                    text_cols=text_cols,
                    out_col=out_col,
                    question=question,
                    choices=choices,
                    prob_col=args.get("prob_col"),
                    where=args.get("where"),
                    limit=args.get("limit"),
                    batch_size=batch_size,
                    base_url=s1_url,
                    backend=backend,
                    read_only=read_only,
                )
                return {"ok": True, "mode": "sqlite_choice", "backend": backend, **res}

            if not statement:
                raise ValueError("noul mode requires 'statement'.")
            res = score_sqlite_noul(
                db_path=db_path,
                table=table,
                id_col=id_col,
                text_cols=text_cols,
                out_col=out_col,
                statement=str(statement),
                where=args.get("where"),
                limit=args.get("limit"),
                batch_size=batch_size,
                base_url=s1_url,
                backend=backend,
                read_only=read_only,
            )
            return {"ok": True, "mode": "sqlite_noul", "backend": backend, **res}

        # In-memory list mode
        items = args.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError("Provide non-empty 'items' list or 'db_path' for SQLite scoring.")
        str_items = [str(x) for x in items]
        client = System1Client(backend=backend, base_url=s1_url, default_batch_size=batch_size)

        if mode == "choice":
            if not choices:
                raise ValueError("choice mode requires 'choices'.")
            question = str(args.get("question") or "Classify each item into the best matching choice.")
            results = client.classify_batch(
                str_items, choices=choices, question=question, batch_size=batch_size
            )
            return {
                "ok": True,
                "mode": "list_choice",
                "backend": client.backend.name,
                "count": len(results),
                "results": [
                    {
                        "item": r.item,
                        "choice": r.choice,
                        "confidence": round(r.confidence, 4),
                        "answer_confidence": round(r.answer_confidence, 4),
                        "probabilities": {k: round(v, 4) for k, v in r.probabilities.items()},
                    }
                    for r in results
                ],
                "stats": client.stats.to_dict(),
            }

        if not statement:
            raise ValueError("noul mode requires 'statement'.")
        results_n = client.noul_batch(str_items, statement=str(statement), batch_size=batch_size)
        return {
            "ok": True,
            "mode": "list_noul",
            "backend": client.backend.name,
            "count": len(results_n),
            "results": [
                {
                    "item": r.item,
                    "probability": round(r.probability, 4),
                    "confidence": round(r.confidence, 4),
                }
                for r in results_n
            ],
            "stats": client.stats.to_dict(),
        }

    def _tool_s1_safety_check(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        command = str(args.get("command") or "")
        if not command.strip():
            raise ValueError("'command' is required.")
        threshold = float(args.get("threshold") if args.get("threshold") is not None else 0.72)
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = self._server_s1_url(backend)

        # Fail-closed is strictly enforced for MCP safety checks (never agent-overridable)
        client = System1Client(
            backend=backend,
            base_url=s1_url,
            fail_open_on_error=False,
        )
        verdict = client.safety_gate(command, threshold=threshold)
        return {
            "ok": True,
            "command": command,
            "allowed": verdict.allowed,
            "risk_prob": round(verdict.risk_prob, 4),
            "threshold": threshold,
            "reason": verdict.reason,
            "hard_blocked": verdict.hard_blocked,
            "rule_matched": verdict.rule_matched,
            "backend": verdict.backend,
            "latency_ms": round(verdict.latency_ms, 2),
        }

    def _tool_contract_search(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        pages_path = str(args.get("pages_path") or "")
        query = str(args.get("query") or "").strip()
        if not pages_path or not query:
            raise ValueError("'pages_path' and 'query' are required.")
        resolved_pages = self._check_path(pages_path)
        limit = max(1, min(30, int(args.get("limit") or 6)))
        s1_rerank = bool(args.get("s1_rerank", True))
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = self._server_s1_url(backend)

        mem = self._get_indexed_contract(str(resolved_pages))
        s1_used = False
        hits: list[dict[str, Any]]
        if s1_rerank:
            try:
                client = System1Client(backend=backend, base_url=s1_url, timeout_s=15.0)
                hits = mem.search_contract(query=query, limit=limit, system1=client)
                s1_used = True
            except Exception:
                hits = mem.search_contract(query=query, limit=limit, system1=None)
        else:
            hits = mem.search_contract(query=query, limit=limit, system1=None)

        return {
            "ok": True,
            "pages_path": str(resolved_pages),
            "query": query,
            "s1_reranked": s1_used,
            "count": len(hits),
            "hits": hits,
        }

    def _tool_contract_read_page(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        pages_path = str(args.get("pages_path") or "")
        raw_page = args.get("page_number")
        if raw_page is None:
            raw_page = args.get("page")
        if not pages_path or raw_page is None:
            raise ValueError("'pages_path' and 'page_number' are required.")
        resolved_pages = self._check_path(pages_path)
        start_line = max(1, int(args.get("start_line") or 1))
        max_lines = max(1, min(2000, int(args.get("max_lines") or 1000)))

        mem = self._get_indexed_contract(str(resolved_pages))
        res = mem.expand(page_num=int(raw_page), start_line=start_line, max_lines=max_lines)
        if not res.get("ok"):
            raise ValueError(str(res.get("error") or f"Failed to read page {raw_page}"))
        return res

    def _tool_bigacr_audit_workspace(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        workspace_dir = str(args.get("workspace_dir") or "")
        if not workspace_dir:
            raise ValueError("'workspace_dir' is required.")
        resolved_ws = self._check_path(workspace_dir)
        raw_out = args.get("out_path")
        resolved_out = self._check_path(raw_out) if raw_out else None
        top_k = max(1, min(200, int(args.get("top_k") or 15)))
        include_all = bool(args.get("include_all_findings", False))
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        laya_url = self._server_s1_url(backend)
        laya_model = str(args.get("laya_model") or os.environ.get("LAYA_MODEL") or "english")
        batch_size = max(1, int(args.get("batch_size") or 8))

        payload = run_bigacr_audit(
            workspace_dir=resolved_ws,
            out_path=resolved_out,
            laya_url=laya_url,
            laya_model=laya_model,
            s1_backend=backend,
            batch_size=batch_size,
        )
        findings = payload["findings"]
        top_findings = sorted(findings, key=lambda f: float(f.get("overcharge_usd", 0.0)), reverse=True)[:top_k]

        cited_pages: list[int] = []
        for f in top_findings:
            cited_pages.extend(int(p) for p in f.get("cited_pdf_pages", []))
        contract_path = resolved_ws / "contract_pages.json"
        page_proofs = collect_page_proofs(contract_path, cited_pages)

        result: dict[str, Any] = {
            "ok": True,
            "workspace": payload["workspace"],
            "out_path": str(resolved_out) if resolved_out else None,
            "runtime_cost_usd": payload["runtime_cost_usd"],
            "total_findings": payload["telemetry"]["total_findings"],
            "total_flagged_overcharge_usd": payload["telemetry"]["total_flagged_overcharge_usd"],
            "wall_clock_seconds": payload["telemetry"]["wall_clock_seconds"],
            "by_trap_type": payload["telemetry"]["by_trap_type"],
            "top_findings": top_findings,
            "page_proofs": page_proofs,
            "laya_stats": payload["telemetry"]["laya_stats"],
        }
        if include_all:
            result["findings"] = findings
        return result

    def _tool_ingest_messy_folder(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        input_dir = str(args.get("input_dir") or "").strip()
        output_dir = str(args.get("output_dir") or "").strip()
        if not input_dir or not output_dir:
            raise ValueError("'input_dir' and 'output_dir' are required.")
        resolved_in = self._check_path(input_dir)
        resolved_out = self._check_path(output_dir)
        ocr_scanned_pdfs = bool(args.get("ocr_scanned_pdfs", True))

        report = ingest_folder(
            input_dir=resolved_in,
            output_dir=resolved_out,
            ocr_scanned_pdfs=ocr_scanned_pdfs,
        )
        s = report.stats
        tables_summary = [
            {
                "table_name": t.table_name,
                "source_file": t.source_file,
                "sheet_name": t.sheet_name,
                "row_count": t.row_count,
                "column_count": len(t.columns),
                "columns": [c.name for c in t.columns],
                "null_rates": t.null_rates,
                "currency_parse_count": t.currency_parse_count,
                "date_parse_count": t.date_parse_count,
                "exact_duplicate_rows": t.exact_duplicate_rows,
                "near_duplicate_candidates": t.near_duplicate_candidates,
                "entity_columns": t.entity_columns,
            }
            for t in report.tables
        ]
        vendor_alias_clusters = [c.to_dict() for c in report.entity_clusters if c.variant_count > 1]
        dup_by_table = {
            t.table_name: {
                "exact_duplicate_rows": t.exact_duplicate_rows,
                "near_duplicate_candidates": t.near_duplicate_candidates,
            }
            for t in report.tables
            if t.exact_duplicate_rows or t.near_duplicate_candidates
        }

        return {
            "ok": True,
            "input_dir": report.input_dir,
            "output_dir": report.output_dir,
            "ledger_db_path": report.ledger_db_path,
            "documents_db_path": report.documents_db_path,
            "documents_pages_path": report.documents_pages_path,
            "manifest_path": report.manifest_path,
            "tables": tables_summary,
            "row_counts": {t.table_name: t.row_count for t in report.tables},
            "total_rows": s["total_rows"],
            "vendor_alias_clusters": vendor_alias_clusters,
            "entity_cluster_count": s["entity_cluster_count"],
            "multi_variant_cluster_count": s["multi_variant_cluster_count"],
            "duplicate_candidates": {
                "exact_duplicate_rows": s["total_exact_duplicate_rows"],
                "near_duplicate_candidates": s["total_near_duplicate_candidates"],
                "by_table": dup_by_table,
            },
            "ocr_pages": s["ocr_pages"],
            "indexed_doc_count": s["document_count"],
            "total_pages": s["total_pages"],
            "documents": [d.to_dict() for d in report.documents],
            "warnings": report.warnings[:50],
            "warning_count": len(report.warnings),
            "stats": s,
        }

    def _tool_run_rulebook_audit_packet(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        rulebook_path = str(args.get("rulebook_path") or "").strip()
        ledger_db = str(args.get("ledger_db") or "").strip()
        output_dir = str(args.get("output_dir") or "").strip()
        if not rulebook_path or not ledger_db or not output_dir:
            raise ValueError("'rulebook_path', 'ledger_db', and 'output_dir' are required.")
        resolved_rb = self._check_path(rulebook_path)
        resolved_ledger = self._check_path(ledger_db)
        resolved_out = self._check_path(output_dir)

        docs_path = args.get("docs_path")
        if isinstance(docs_path, str) and not docs_path.strip():
            docs_path = None
        resolved_docs = self._check_path(docs_path) if docs_path else None

        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "gemini_decision_2")
        top_k = max(1, min(200, int(args.get("top_k") or 15)))
        dry_run = bool(args.get("dry_run", False))
        max_cost_usd = float(args["max_cost_usd"]) if args.get("max_cost_usd") is not None else None
        env_file = self._server_env_file()

        report = run_rulebook_audit(
            rulebook_path=resolved_rb,
            ledger_db=resolved_ledger,
            docs_path=resolved_docs,
            s1_backend=backend,
            env_file=env_file,
            dry_run=dry_run,
            max_cost_usd=max_cost_usd,
        )
        outputs = render_proof_packet(report, resolved_out)

        citation_summary = {
            "total_rules": len(report.rule_summaries),
            "verified_rules": report.verified_citations_count,
            "unverified_rules": report.unverified_citations_count,
            "by_rule": [
                {
                    "rule_id": r.rule_id,
                    "citation_verified": r.citation_verified,
                    "citation_status": r.citation_status,
                    "citation_warning": r.citation_warning,
                }
                for r in report.rule_summaries
            ],
        }

        return {
            "ok": report.failed_rules_count == 0,
            "audit_id": report.audit_id,
            "rulebook_id": report.rulebook_id,
            "domain": report.domain,
            "title": report.title,
            "s1_backend": report.s1_backend,
            "dry_run": dry_run,
            "runtime_ms": round(report.runtime_ms, 2),
            "receipt_sha256": report.receipt_sha256,
            "records_scanned": report.records_scanned,
            "total_high_confidence_exposure_usd": round(report.total_high_confidence_exposure_usd, 2),
            "total_needs_review_exposure_usd": round(report.total_needs_review_exposure_usd, 2),
            "total_flagged_exposure_usd": round(report.total_flagged_exposure_usd, 2),
            "triage_counts": {
                "HIGH_CONFIDENCE": report.high_confidence_count,
                "NEEDS_REVIEW": report.needs_review_count,
                "CLEAN": report.clean_count,
            },
            "high_confidence_count": report.high_confidence_count,
            "needs_review_count": report.needs_review_count,
            "clean_count": report.clean_count,
            "verified_citations_count": report.verified_citations_count,
            "unverified_citations_count": report.unverified_citations_count,
            "failed_rules_count": report.failed_rules_count,
            "citation_summary": citation_summary,
            "s1_calls": report.s1_calls,
            "s1_items_scored": report.s1_items_scored,
            "s1_input_tokens": report.s1_input_tokens,
            "s1_estimated_cost_usd": round(report.s1_estimated_cost_usd, 6),
            "total_findings": len(report.findings),
            "top_findings": [f.to_dict() for f in report.findings[:top_k]],
            "rule_summaries": [r.to_dict() for r in report.rule_summaries],
            "outputs": outputs,
            "proof_packet_html": outputs["html"],
            "audit_export_csv": outputs["csv"],
            "audit_report_json": outputs["json"],
        }

    def _tool_validate_rulebook(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        rulebook_path = str(args.get("rulebook_path") or "").strip()
        if not rulebook_path:
            raise ValueError("'rulebook_path' is required.")
        resolved_rb = self._check_path(rulebook_path)
        raw_ledger = args.get("ledger_db")
        if isinstance(raw_ledger, str) and not raw_ledger.strip():
            raw_ledger = None
        resolved_ledger = self._check_path(raw_ledger) if raw_ledger else None

        errors = validate_rulebook(resolved_rb, ledger_db=resolved_ledger)
        return {
            "ok": len(errors) == 0,
            "rulebook_path": str(resolved_rb),
            "ledger_db": str(resolved_ledger) if resolved_ledger else None,
            "error_count": len(errors),
            "errors": errors,
        }

    def _tool_create_rulebook(self, args: dict[str, Any]) -> dict[str, Any]:
        self._reject_forbidden_args(args)
        docs_source = str(args.get("docs_source") or "").strip()
        out_path = str(args.get("out_path") or "").strip()
        if not docs_source or not out_path:
            raise ValueError("'docs_source' and 'out_path' are required.")
        resolved_docs = self._check_path(docs_source)
        resolved_out = self._check_path(out_path)
        raw_ledger = args.get("ledger_db")
        if isinstance(raw_ledger, str) and not raw_ledger.strip():
            raw_ledger = None
        resolved_ledger = self._check_path(raw_ledger) if raw_ledger else None

        doc_names = args.get("doc_names")
        if doc_names is not None and not isinstance(doc_names, list):
            raise ValueError("'doc_names' must be a list of document filenames.")
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "gemini_decision_2")
        env_file = self._server_env_file()

        draft = create_rulebook_draft(
            resolved_docs,
            ledger_db=resolved_ledger,
            doc_names=[str(x) for x in doc_names] if doc_names else None,
            s1_backend=backend,
            env_file=env_file,
            enable_vision=bool(args.get("enable_vision", True)),
            enable_second_pass=bool(args.get("enable_second_pass", True)),
            human_preinput=str(args["human_preinput"]) if args.get("human_preinput") else None,
            domain_hint=str(args.get("domain_hint") or "general_audit"),
            out_path=resolved_out,
        )
        return {
            "ok": len(draft.validation_errors) == 0,
            "out_path": str(resolved_out),
            "coverage_summary": draft.coverage_summary,
            "validation_errors": draft.validation_errors,
            "human_gate_checklist": draft.human_gate_checklist,
            "unmapped_clauses": [u.to_dict() for u in draft.unmapped_clauses],
            "stats": draft.stats.to_dict(),
        }

    # ------------------------------------------------------------------
    # JSON-RPC 2.0 Dispatcher
    # ------------------------------------------------------------------

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        dispatch = {
            "s1_classify_batch": self._tool_s1_classify_batch,
            "s1_safety_check": self._tool_s1_safety_check,
            "contract_search": self._tool_contract_search,
            "contract_read_page": self._tool_contract_read_page,
            "bigacr_audit_workspace": self._tool_bigacr_audit_workspace,
            "ingest_messy_folder": self._tool_ingest_messy_folder,
            "run_rulebook_audit_packet": self._tool_run_rulebook_audit_packet,
            "validate_rulebook": self._tool_validate_rulebook,
            "create_rulebook": self._tool_create_rulebook,
        }
        handler = dispatch.get(name)
        if handler is None:
            raise UnknownToolError(f"Unknown tool: {name}")
        return handler(arguments or {})

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request. Returns None for notifications."""
        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        has_id = "id" in req
        req_id = req.get("id")
        method = str(req.get("method") or "")
        params = req.get("params") or {}

        # Notifications (no id) must not receive a response
        if not has_id:
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion") if isinstance(params, dict) else None
            proto = str(client_proto) if isinstance(client_proto, str) and client_proto else DEFAULT_PROTOCOL_VERSION
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {
                        "tools": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": SERVER_NAME,
                        "version": SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

        if method == "tools/call":
            if not isinstance(params, dict) or not params.get("name"):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "tools/call requires 'name'"},
                }
            tool_name = str(params["name"])
            tool_args = params.get("arguments")
            if tool_args is None:
                tool_args = {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "'arguments' must be a JSON object"},
                }
            try:
                data = self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}
                        ],
                        "structuredContent": data,
                        "isError": False,
                    },
                }
            except UnknownToolError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            except Exception as exc:
                err_payload = {"ok": False, "tool": tool_name, "error": str(exc)}
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps(err_payload, ensure_ascii=False, indent=2)}
                        ],
                        "structuredContent": err_payload,
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


# ---------------------------------------------------------------------------
# Stdio Transport (supports both MCP newline-delimited JSON and Content-Length)
# ---------------------------------------------------------------------------


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message. Returns (parsed_obj_or_None_on_eof, framing_mode).

    Handles both newline-delimited JSON and full LSP header blocks (any header order,
    case-insensitive, e.g. Content-Type before Content-Length).
    """
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue

        # JSON-L framing
        if stripped.startswith(b"{") or stripped.startswith(b"["):
            try:
                return json.loads(stripped.decode("utf-8")), "jsonl"
            except Exception as exc:
                raise _FramedParseError(f"Parse error: {exc}", "jsonl") from exc

        # LSP header-framed block (e.g. Content-Type / Content-Length in any order)
        if b":" in stripped:
            headers: dict[bytes, bytes] = {}
            cur_line = stripped
            while True:
                if b":" in cur_line:
                    k, v = cur_line.split(b":", 1)
                    headers[k.strip().lower()] = v.strip()
                nxt = stream.readline()
                if not nxt or nxt in (b"\r\n", b"\n"):
                    break
                cur_line = nxt.strip()

            raw_len = headers.get(b"content-length")
            if raw_len is None:
                raise _FramedParseError("Missing Content-Length header", "lsp")
            try:
                content_length = int(raw_len)
            except (TypeError, ValueError) as exc:
                raise _FramedParseError(f"Invalid Content-Length header: {raw_len!r}", "lsp") from exc
            if content_length < 0 or content_length > MAX_MCP_MESSAGE_BYTES:
                raise _FramedParseError(f"Content-Length out of range: {content_length}", "lsp")

            body = _read_exact(stream, content_length)
            if len(body) < content_length:
                return None, "lsp"
            try:
                return json.loads(body.decode("utf-8")), "lsp"
            except Exception as exc:
                raise _FramedParseError(f"Parse error: {exc}", "lsp") from exc

        # Unrecognized non-empty line -> JSON parse error under jsonl framing
        try:
            return json.loads(stripped.decode("utf-8")), "jsonl"
        except Exception as exc:
            raise _FramedParseError(f"Parse error: {exc}", "jsonl") from exc


def _write_message(stream: BinaryIO, payload: dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing == "lsp":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(
    in_stream: BinaryIO | None = None,
    out_stream: BinaryIO | None = None,
) -> int:
    stdin_bin = in_stream or sys.stdin.buffer
    stdout_bin = out_stream or sys.stdout.buffer
    server = LocalHarnessMCPServer()
    try:
        while True:
            try:
                msg, framing = _read_message(stdin_bin)
            except _FramedParseError as exc:
                _write_message(
                    stdout_bin,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": str(exc)},
                    },
                    exc.framing,
                )
                continue
            except json.JSONDecodeError as exc:
                _write_message(
                    stdout_bin,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    },
                    "jsonl",
                )
                continue
            if msg is None:
                break
            resp = server.handle_request(msg)
            if resp is not None:
                _write_message(stdout_bin, resp, framing)
    finally:
        server.close()
    return 0


def _load_env_file_if_unset() -> None:
    """Optionally load unset env vars from HARNESS_ENV_FILE (keeps secrets out of mcp_config.json)."""
    load_env_file_if_unset(os.environ.get("HARNESS_ENV_FILE"))


def main() -> int:
    _load_env_file_if_unset()
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
