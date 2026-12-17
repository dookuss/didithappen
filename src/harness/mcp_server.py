"""Zero-dependency stdlib Python MCP stdio JSON-RPC 2.0 Server for Antigravity.

Exposes the $0 local 3-Pillar System-1 Harness directly to Antigravity (or any MCP
stdio client) over JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`):

Tools exposed:
1. `s1_classify_batch`         - Bulk CUDA Laya classification or Noul scoring over lists or SQLite columns
2. `s1_safety_check`           - Hard-Wall + CUDA Laya bash command safety risk check
3. `contract_search`           - FTS5 + CUDA Laya reranked search over any 1-indexed contract_pages.json
4. `contract_read_page`        - Exact verbatim 1-indexed page quote retrieval
5. `bigacr_audit_workspace`    - Deterministic Code Mode + Tree Memory + CUDA Laya BigACR audit engine
6. `ingest_messy_folder`       - Universal messy-folder ingester -> SQLite Ledger + FTS5 Document Tree + Data Quality X-Ray
7. `run_rulebook_audit_packet` - Declarative rulebook audit + verified citations + clickable offline Proof Packet renderer

Run via:
    PYTHONPATH=src python3 -m harness.mcp_server
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, BinaryIO

from .bigacr_engine import collect_page_proofs, run_bigacr_audit
from .ingest import ingest_folder
from .proof_packet import render_proof_packet
from .rulebook import run_rulebook_audit
from .s1_cli import classify_sqlite_column, score_sqlite_noul
from .system1 import System1Client
from .tree_memory import TreeMemory


SERVER_NAME = "local-system1-harness"
SERVER_VERSION = "0.1.0"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "s1_classify_batch",
        "description": (
            "Bulk local CUDA System 1 (Laya) discrete classification or binary Noul probability "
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
                    "description": "System 1 backend: laya|jev|gemini_decision_2|heuristic (default: laya).",
                },
                "s1_url": {"type": "string", "description": "Optional System 1 URL override."},
            },
            "required": [],
        },
    },
    {
        "name": "s1_safety_check",
        "description": (
            "Two-stage deterministic Hard-Wall + local CUDA System 1 (Laya) safety risk check "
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
                    "description": "System 1 backend: laya|jev|gemini_decision_2|heuristic (default: laya).",
                },
                "s1_url": {"type": "string", "description": "Optional System 1 URL override."},
                "fail_open": {
                    "type": "boolean",
                    "description": "If true, allow when System 1 is unreachable after hard-wall passes (default: false).",
                },
            },
            "required": ["command"],
        },
    },
    {
        "name": "contract_search",
        "description": (
            "Full-text SQLite FTS5 + optional local CUDA Laya reranked search over any "
            "1-indexed contract_pages.json file."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pages_path": {"type": "string", "description": "Path to 1-indexed contract_pages.json."},
                "query": {"type": "string", "description": "Clause, keyword, or question to search."},
                "limit": {"type": "integer", "description": "Maximum hits to return (default: 6)."},
                "s1_rerank": {
                    "type": "boolean",
                    "description": "Rerank FTS5 hits using local System 1 (default: true; falls back cleanly to BM25 if unavailable).",
                },
                "backend": {"type": "string", "description": "System 1 backend (default: laya)."},
                "s1_url": {"type": "string", "description": "Optional System 1 URL override."},
            },
            "required": ["pages_path", "query"],
        },
    },
    {
        "name": "contract_read_page",
        "description": (
            "Retrieve exact verbatim 1-indexed page text, printed page number, and section headings "
            "from any contract_pages.json file."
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
            "Run the $0 deterministic Code Mode + O(log N) Tree Memory + local CUDA Laya BigACR "
            "forensic construction audit engine over an audit workspace (contract_pages.json + "
            "audit_ledger.sqlite) and return top flagged exceptions with exact 1-indexed page proofs."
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
                "laya_url": {"type": "string", "description": "Local Laya URL (default: http://127.0.0.1:8797)."},
                "laya_model": {"type": "string", "description": "Pinned Laya model name (default: english)."},
                "backend": {"type": "string", "description": "System 1 backend: laya|heuristic (default: laya)."},
                "batch_size": {"type": "integer", "description": "System 1 batch size (default: 8)."},
            },
            "required": ["workspace_dir"],
        },
    },
    {
        "name": "ingest_messy_folder",
        "description": (
            "Universal Messy-Folder Ingester: convert any folder of PDFs (text or scanned with OCR), "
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
            "Run a declarative JSON/YAML audit rulebook over any SQLite ledger + indexed document corpus "
            "(with anti-hallucination citation verification and 3-bucket calibrated System-1 triage), then "
            "render a clickable offline Proof Packet (proof_packet.html + audit_export.csv + audit_report.json)."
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
                    "description": "System 1 backend: gemini_decision_2|laya|jev|heuristic (default: HARNESS_S1_BACKEND or gemini_decision_2).",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of top flagged exceptions to return inline (default: 15).",
                },
                "env_file": {
                    "type": "string",
                    "description": "Optional .env file path for GEMINI_API_KEY or backend settings.",
                },
            },
            "required": ["rulebook_path", "ledger_db", "output_dir"],
        },
    },
]


class LocalHarnessMCPServer:
    """In-process & stdio JSON-RPC 2.0 MCP server for the Local System-1 Harness."""

    def __init__(self) -> None:
        self._page_cache: dict[tuple[str, int], TreeMemory] = {}

    def close(self) -> None:
        for mem in self._page_cache.values():
            try:
                mem.close()
            except Exception:
                pass
        self._page_cache.clear()

    def _get_indexed_contract(self, pages_path: str) -> TreeMemory:
        p = Path(pages_path).expanduser().resolve()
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
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = args.get("s1_url") or os.environ.get("HARNESS_S1_URL")
        batch_size = max(1, int(args.get("batch_size") or 32))
        mode = str(args.get("mode") or "").strip().lower()
        choices = args.get("choices")
        statement = args.get("statement")
        if not mode:
            mode = "choice" if choices is not None else "noul"

        if args.get("db_path"):
            db_path = str(args["db_path"])
            table = str(args.get("table") or "")
            out_col = str(args.get("out_col") or "")
            id_col = str(args.get("id_col") or "rowid")
            raw_cols = args.get("text_cols")
            if isinstance(raw_cols, list) and raw_cols:
                text_cols = [str(c).strip() for c in raw_cols if str(c).strip()]
            else:
                text_cols = [c.strip() for c in str(args.get("text_col") or "").split(",") if c.strip()]
            if not table or not text_cols or not out_col:
                raise ValueError("SQLite mode requires db_path, table, text_col(s), and out_col.")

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
        command = str(args.get("command") or "")
        if not command.strip():
            raise ValueError("'command' is required.")
        threshold = float(args.get("threshold") if args.get("threshold") is not None else 0.72)
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = args.get("s1_url") or os.environ.get("HARNESS_S1_URL")
        fail_open = bool(args.get("fail_open", False))

        client = System1Client(
            backend=backend,
            base_url=s1_url,
            fail_open_on_error=fail_open,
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
        pages_path = str(args.get("pages_path") or "")
        query = str(args.get("query") or "").strip()
        if not pages_path or not query:
            raise ValueError("'pages_path' and 'query' are required.")
        limit = max(1, min(30, int(args.get("limit") or 6)))
        s1_rerank = bool(args.get("s1_rerank", True))
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        s1_url = args.get("s1_url") or os.environ.get("HARNESS_S1_URL")

        mem = self._get_indexed_contract(pages_path)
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
            "pages_path": str(Path(pages_path).expanduser().resolve()),
            "query": query,
            "s1_reranked": s1_used,
            "count": len(hits),
            "hits": hits,
        }

    def _tool_contract_read_page(self, args: dict[str, Any]) -> dict[str, Any]:
        pages_path = str(args.get("pages_path") or "")
        raw_page = args.get("page_number")
        if raw_page is None:
            raw_page = args.get("page")
        if not pages_path or raw_page is None:
            raise ValueError("'pages_path' and 'page_number' are required.")
        start_line = max(1, int(args.get("start_line") or 1))
        max_lines = max(1, min(2000, int(args.get("max_lines") or 1000)))

        mem = self._get_indexed_contract(pages_path)
        res = mem.expand(page_num=int(raw_page), start_line=start_line, max_lines=max_lines)
        if not res.get("ok"):
            raise ValueError(str(res.get("error") or f"Failed to read page {raw_page}"))
        return res

    def _tool_bigacr_audit_workspace(self, args: dict[str, Any]) -> dict[str, Any]:
        workspace_dir = str(args.get("workspace_dir") or "")
        if not workspace_dir:
            raise ValueError("'workspace_dir' is required.")
        out_path = args.get("out_path")
        top_k = max(1, min(200, int(args.get("top_k") or 15)))
        include_all = bool(args.get("include_all_findings", False))
        laya_url = str(args.get("laya_url") or os.environ.get("HARNESS_S1_URL") or "http://127.0.0.1:8797")
        laya_model = str(args.get("laya_model") or os.environ.get("LAYA_MODEL") or "english")
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "laya")
        batch_size = max(1, int(args.get("batch_size") or 8))

        payload = run_bigacr_audit(
            workspace_dir=workspace_dir,
            out_path=out_path,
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
        contract_path = Path(workspace_dir).expanduser().resolve() / "contract_pages.json"
        page_proofs = collect_page_proofs(contract_path, cited_pages)

        result: dict[str, Any] = {
            "ok": True,
            "workspace": payload["workspace"],
            "out_path": str(out_path) if out_path else None,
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
        input_dir = str(args.get("input_dir") or "").strip()
        output_dir = str(args.get("output_dir") or "").strip()
        if not input_dir or not output_dir:
            raise ValueError("'input_dir' and 'output_dir' are required.")
        ocr_scanned_pdfs = bool(args.get("ocr_scanned_pdfs", True))

        report = ingest_folder(
            input_dir=input_dir,
            output_dir=output_dir,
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
        rulebook_path = str(args.get("rulebook_path") or "").strip()
        ledger_db = str(args.get("ledger_db") or "").strip()
        output_dir = str(args.get("output_dir") or "").strip()
        if not rulebook_path or not ledger_db or not output_dir:
            raise ValueError("'rulebook_path', 'ledger_db', and 'output_dir' are required.")
        docs_path = args.get("docs_path")
        if isinstance(docs_path, str) and not docs_path.strip():
            docs_path = None
        backend = str(args.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "gemini_decision_2")
        top_k = max(1, min(200, int(args.get("top_k") or 15)))
        env_file = args.get("env_file")
        if isinstance(env_file, str) and not env_file.strip():
            env_file = None

        report = run_rulebook_audit(
            rulebook_path=rulebook_path,
            ledger_db=ledger_db,
            docs_path=docs_path,
            s1_backend=backend,
            env_file=env_file,
        )
        outputs = render_proof_packet(report, output_dir)

        verified_rules = sum(1 for r in report.rule_summaries if r.citation_verified)
        citation_summary = {
            "total_rules": len(report.rule_summaries),
            "verified_rules": verified_rules,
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
            "ok": True,
            "audit_id": report.audit_id,
            "rulebook_id": report.rulebook_id,
            "domain": report.domain,
            "title": report.title,
            "s1_backend": report.s1_backend,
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
            "unverified_citations_count": report.unverified_citations_count,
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
        }
        handler = dispatch.get(name)
        if handler is None:
            raise KeyError(f"Unknown tool: {name}")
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
            except KeyError as exc:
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


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message. Returns (parsed_obj_or_None_on_eof, framing_mode)."""
    while True:
        line = stream.readline()
        if not line:
            return None, "jsonl"
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            content_length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers until blank line
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(content_length)
            if not body:
                return None, "lsp"
            return json.loads(body.decode("utf-8")), "lsp"
        return json.loads(stripped.decode("utf-8")), "jsonl"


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
    env_file = os.environ.get("HARNESS_ENV_FILE")
    if not env_file:
        return
    p = Path(env_file).expanduser()
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        v = v.strip().strip("\"'")
        if k and v and not os.environ.get(k):
            os.environ[k] = v


def main() -> int:
    _load_env_file_if_unset()
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
