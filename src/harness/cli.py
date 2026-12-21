"""Standalone `local-harness` CLI for DidItHappen / 3-Pillar Local System-1 Harness.

Subcommands:
- `local-harness health`
- `local-harness ingest <input_dir> --out <output_dir> [--no-ocr] [--json]`
- `local-harness validate-rulebook --rulebook <rulebook.json|yaml> [--ledger <ingested_ledger.sqlite>]`
- `local-harness audit-rulebook --rulebook <rulebook.json|yaml> --ledger <ingested_ledger.sqlite> [--docs <documents.sqlite|documents_pages.json>] --out-dir <proof_packet_dir> [--backend gemini_decision_2|laya|heuristic] [--env-file <path>]`
- `didithappen audit-gmp --workspace <dir> --out <findings.json>`
- `local-harness classify --db <sqlite> --table <tbl> --col <col> --out-col <col> ...`
- `local-harness contract-search --pages <contract_pages.json> --query <q>`
- `local-harness contract-page --pages <contract_pages.json> --page <N>`
- `local-harness run --arm full_trio --model qwen2.5-coder:3b --workspace <dir> --task "..."`
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from ._util import default_external_state_dir, load_env_file_if_unset, validate_url
from .agent import ARM_3_FULL_TRIO, VALID_ARMS, HarnessAgent, HarnessConfig
from .gmp_audit_engine import run_construction_gmp_audit
from .ingest import ingest_folder
from .llm_client import OpenAICompatibleClient
from .proof_packet import render_proof_packet
from .rulebook import DEFAULT_MAX_ROWS, run_rulebook_audit, validate_rulebook
from .rulebook_creator import create_rulebook_draft
from .web_ui import serve_ui
from .s1_cli import _parse_choices, classify_sqlite_column, score_sqlite_noul
from .sandbox import _check_bwrap_usable
from .system1 import System1Client
from .tree_memory import TreeMemory


def _probe_ollama(ollama_url: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Check local Ollama HTTP API (`/api/tags`) using stdlib http.client."""
    url = ollama_url.rstrip("/")
    t0 = time.perf_counter()
    try:
        parsed = validate_url(url, allow_loopback_http=True)
    except Exception as exc:
        return {"ok": False, "url": url, "error": str(exc)}
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 11434)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("GET", "/api/tags", headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status >= 400:
            return {
                "ok": False,
                "url": url,
                "status_code": resp.status,
                "latency_ms": latency_ms,
                "error": raw[:200],
            }
        data = json.loads(raw) if raw else {}
        models = [str(m.get("name", "")) for m in (data.get("models") or []) if isinstance(m, dict)]
        return {
            "ok": True,
            "url": url,
            "latency_ms": latency_ms,
            "model_count": len(models),
            "models": models[:25],
        }
    except Exception as exc:
        return {
            "ok": False,
            "url": url,
            "error": str(exc),
        }
    finally:
        conn.close()


def check_health(
    ollama_url: str = "http://127.0.0.1:11434",
    s1_url: str | None = None,
    s1_backend: str = "laya",
) -> dict[str, Any]:
    """Check local Ollama, System 1 backend, and bubblewrap (`bwrap`)."""
    ollama_status = _probe_ollama(ollama_url)

    t0 = time.perf_counter()
    bname = (s1_backend or "laya").strip().lower()
    # B-C1: Only forward s1_url when explicitly provided; never poison non-Laya backends with :8797
    resolved_base_url = s1_url if (s1_url is not None and (bname == "laya" or s1_url)) else None
    try:
        s1 = System1Client(backend=bname, base_url=resolved_base_url, timeout_s=5.0)
        s1_raw = s1.health()
        effective_url = getattr(s1.backend, "base_url", None) or resolved_base_url
        s1_status: dict[str, Any] = {
            "ok": s1_raw.get("status") in ("ok", "configured"),
            "url": effective_url,
            "backend": bname,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "details": s1_raw,
        }
    except Exception as exc:
        s1_status = {
            "ok": False,
            "url": resolved_base_url,
            "backend": bname,
            "error": str(exc),
        }

    bwrap_bin = _check_bwrap_usable()
    bwrap_status = {
        "ok": bwrap_bin is not None,
        "available": bwrap_bin is not None,
        "path": bwrap_bin,
    }

    overall_ok = bool(ollama_status["ok"] and s1_status["ok"] and bwrap_status["ok"])
    return {
        "ok": overall_ok,
        "ollama": ollama_status,
        "system1": s1_status,
        "bwrap": bwrap_status,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-harness",
        description="DidItHappen / 3-Pillar Local System-1 Agent Harness CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. health
    p_health = sub.add_parser("health", help="Check local Ollama, System 1, and bwrap")
    p_health.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        help="Ollama base URL (default: http://127.0.0.1:11434)",
    )
    p_health.add_argument(
        "--s1-url",
        default=None,
        help="Optional System 1 URL override (Laya defaults to HARNESS_S1_URL or http://127.0.0.1:8797)",
    )
    p_health.add_argument(
        "--backend",
        default="laya",
        help="System 1 backend (laya|gemini_decision_2|heuristic; default: laya)",
    )
    p_health.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any component (Ollama, System 1, bwrap) is unhealthy",
    )

    # 2. audit-gmp
    p_audit = sub.add_parser(
        "audit-gmp",
        help="Run the DidItHappen Hybrid Mode forensic construction GMP audit engine",
    )
    p_audit.add_argument("--workspace", required=True, type=Path, help="Audit workspace directory")
    p_audit.add_argument("--out", required=True, type=Path, help="Output path for findings JSON")
    p_audit.add_argument(
        "--laya-url",
        default=None,
        help="Optional local Laya URL override (only used when --backend laya)",
    )
    p_audit.add_argument("--laya-model", default=os.environ.get("LAYA_MODEL", "english"))
    p_audit.add_argument("--backend", default="laya", help="System 1 backend (laya|gemini_decision_2|heuristic)")
    p_audit.add_argument("--batch-size", type=int, default=8, help="System 1 batch size (default: 8)")

    # 3. classify
    p_cls = sub.add_parser(
        "classify",
        help="Bulk System 1 classification or Noul scoring on a SQLite table column",
    )
    p_cls.add_argument("--db", required=True, help="Path to SQLite database")
    p_cls.add_argument("--table", required=True, help="SQLite table name")
    p_cls.add_argument(
        "--col",
        "--text-col",
        dest="col",
        required=True,
        help="Comma-separated text column(s) to score",
    )
    p_cls.add_argument("--out-col", default=None, help="Destination column name to create/update (required unless --read-only)")
    p_cls.add_argument("--id-col", default="rowid", help="Primary key column (default: rowid)")
    p_cls.add_argument("--question", default=None, help="Classification question (choice mode)")
    p_cls.add_argument(
        "--choices",
        default=None,
        help="Comma-separated labels, JSON array, OR JSON object of label->description (choice mode)",
    )
    p_cls.add_argument(
        "--statement",
        default=None,
        help="Binary true/false statement (noul mode; alternative to --choices)",
    )
    p_cls.add_argument("--prob-col", default=None, help="Optional confidence column (choice mode)")
    p_cls.add_argument("--where", default=None, help="Optional SQL WHERE clause")
    p_cls.add_argument("--limit", type=int, default=None, help="Optional max rows to score")
    p_cls.add_argument("--batch-size", type=int, default=32, help="System 1 batch size (default: 32)")
    p_cls.add_argument("--read-only", action="store_true", help="Score read-only without mutating the SQLite DB")
    p_cls.add_argument(
        "--s1-url",
        default=None,
        help="Optional System 1 URL override (Laya defaults to HARNESS_S1_URL or http://127.0.0.1:8797)",
    )
    p_cls.add_argument("--backend", default="laya", help="System 1 backend (laya|gemini_decision_2|heuristic)")

    # 4. contract-search
    p_cs = sub.add_parser(
        "contract-search",
        help="FTS5 (+ optional System 1 reranked) search over contract_pages.json",
    )
    p_cs.add_argument("--pages", required=True, type=Path, help="Path to contract_pages.json")
    p_cs.add_argument("--query", "-q", required=True, help="Search query")
    p_cs.add_argument("--limit", type=int, default=6, help="Max results (default: 6)")
    p_cs.add_argument("--s1-rerank", action="store_true", help="Rerank hits with System 1")
    p_cs.add_argument(
        "--s1-url",
        default=None,
        help="Optional System 1 URL override",
    )
    p_cs.add_argument("--backend", default="laya", help="System 1 backend when --s1-rerank is set")

    # 5. contract-page
    p_cp = sub.add_parser(
        "contract-page",
        help="Retrieve exact verbatim 1-indexed page from contract_pages.json",
    )
    p_cp.add_argument("--pages", required=True, type=Path, help="Path to contract_pages.json")
    p_cp.add_argument("--page", "--page-num", dest="page", required=True, type=int, help="1-indexed page number")
    p_cp.add_argument("--start-line", type=int, default=1, help="1-indexed start line (default: 1)")
    p_cp.add_argument("--max-lines", type=int, default=1000, help="Max lines to return (default: 1000)")

    # 6. run
    p_run = sub.add_parser(
        "run",
        help="Run the unified 4-arm HarnessAgent over a local workspace",
    )
    p_run.add_argument("--arm", default=ARM_3_FULL_TRIO, choices=VALID_ARMS, help="Harness arm")
    p_run.add_argument("--model", default="qwen2.5-coder:3b", help="OpenAI-compatible / Ollama model")
    p_run.add_argument(
        "--base-url",
        default=os.environ.get("HARNESS_LLM_BASE_URL", "http://127.0.0.1:11434/v1"),
        help="OpenAI-compatible LLM base URL",
    )
    p_run.add_argument(
        "--api-key",
        default=None,
        help="DEPRECATED (leaks in argv): prefer HARNESS_LLM_API_KEY / OPENAI_API_KEY env var or --env-file",
    )
    p_run.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file providing API keys without command-line exposure",
    )
    p_run.add_argument("--workspace", required=True, type=Path, help="Workspace directory")
    p_run.add_argument("--workspace-rw", action="store_true", help="Allow writes inside workspace")
    p_run.add_argument("--task", required=True, help="Task instruction prompt")
    p_run.add_argument("--task-id", default="cli_task", help="Task identifier for receipts.db")
    p_run.add_argument(
        "--state-dir",
        type=Path,
        default=None,
        help="External state dir for memory.sqlite and receipts.db (default: XDG external didithappen state dir)",
    )
    p_run.add_argument("--contract-pages", type=Path, default=None, help="Optional contract_pages.json path")
    p_run.add_argument("--max-turns", type=int, default=16, help="Maximum agent turns (default: 16)")
    p_run.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per turn")
    p_run.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    p_run.add_argument(
        "--s1-url",
        default=None,
        help="Optional System 1 URL override (Laya defaults to HARNESS_S1_URL or http://127.0.0.1:8797)",
    )
    p_run.add_argument("--s1-backend", default="laya", help="System 1 backend (laya|gemini_decision_2|heuristic)")
    p_run.add_argument("--two-tool", action="store_true", help="Expose legacy 2-tool (bash+expand) schema")
    p_run.add_argument("--no-bwrap", action="store_true", help="Disable bubblewrap sandbox (requires --i-understand-unsandboxed)")
    p_run.add_argument(
        "--i-understand-unsandboxed",
        action="store_true",
        help="Explicit acknowledgement required alongside --no-bwrap to execute bash without OS sandboxing",
    )
    p_run.add_argument(
        "--allow-host-network",
        action="store_true",
        help="Allow sandboxed commands to access host network (disables --unshare-net; default: off)",
    )
    p_run.add_argument(
        "--s1-unix-socket",
        type=Path,
        default=None,
        help="Optional Unix domain socket path bind-mounted for local System 1 without opening host network",
    )

    # 7. ingest
    p_ing = sub.add_parser(
        "ingest",
        help="Universal Messy-Folder Ingester -> SQLite Ledger + FTS5 Document Tree + Data Quality X-Ray",
    )
    p_ing.add_argument(
        "input_dir",
        type=Path,
        help="Messy folder containing PDFs, XLSX, CSV/TSV, DOCX, JSON, TXT/MD",
    )
    p_ing.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        required=True,
        type=Path,
        help="Destination directory for ingested_ledger.sqlite, documents.sqlite, documents_pages.json, and manifest",
    )
    p_ing.add_argument(
        "--no-ocr",
        action="store_true",
        help="Disable pdftoppm + tesseract OCR fallback on scanned PDFs",
    )
    p_ing.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print full JSON Data Quality X-Ray report to stdout",
    )

    # 8. audit-rulebook
    p_rb = sub.add_parser(
        "audit-rulebook",
        help="Run a declarative JSON/YAML audit rulebook over a SQLite ledger + doc corpus and render a Clickable Proof Packet",
    )
    p_rb.add_argument(
        "--rulebook",
        required=True,
        type=Path,
        help="Path to declarative rulebook (.json/.yaml/.yml)",
    )
    p_rb.add_argument(
        "--ledger",
        required=True,
        type=Path,
        help="Path to ingested_ledger.sqlite database",
    )
    p_rb.add_argument(
        "--docs",
        default=None,
        type=Path,
        help="Optional path to documents.sqlite, documents_pages.json, contract_pages.json, or directory",
    )
    p_rb.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory for proof_packet.html, audit_export.csv, and audit_report.json",
    )
    p_rb.add_argument(
        "--backend",
        default=os.environ.get("HARNESS_S1_BACKEND") or "gemini_decision_2",
        help="System 1 backend (gemini_decision_2|laya|heuristic; default: gemini_decision_2)",
    )
    p_rb.add_argument(
        "--env-file",
        default=None,
        type=Path,
        help="Optional .env file providing GEMINI_API_KEY or backend configuration",
    )
    p_rb.add_argument(
        "--strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exit non-zero when any audit rule fails with an error (default: --strict; pass --no-strict to allow)",
    )
    p_rb.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate SQL, citations, and candidate counts with 0 System-1 API calls",
    )
    p_rb.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="Optional global System-1 USD spend cap",
    )
    p_rb.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help=f"Per-query SQLite row limit (default: {DEFAULT_MAX_ROWS})",
    )
    p_rb.add_argument(
        "--s1-cache",
        type=Path,
        default=None,
        help="Optional SQLite cache path for System-1 rulebook scoring results",
    )

    # 9. validate-rulebook
    p_val = sub.add_parser(
        "validate-rulebook",
        help="Validate a declarative audit rulebook schema, SQL safety, and optional SQLite ledger columns",
    )
    p_val.add_argument(
        "--rulebook",
        required=True,
        type=Path,
        help="Path to declarative rulebook (.json/.yaml/.yml)",
    )
    p_val.add_argument(
        "--ledger",
        default=None,
        type=Path,
        help="Optional SQLite ledger DB to verify table and column existence",
    )

    # 10. create-rulebook
    p_cr = sub.add_parser(
        "create-rulebook",
        help="Auto-compile a schema-validated, citation-verified draft rulebook + Human Gate checklist from a contract and ledger",
    )
    p_cr.add_argument(
        "--docs",
        required=True,
        type=Path,
        help="Path to ingested documents.sqlite or documents_pages.json / contract_pages.json",
    )
    p_cr.add_argument(
        "--ledger",
        default=None,
        type=Path,
        help="Optional ingested_ledger.sqlite to profile schema and compile self-tested executable rules",
    )
    p_cr.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path to save compiled draft rulebook.json",
    )
    p_cr.add_argument(
        "--report-out",
        default=None,
        type=Path,
        help="Optional output path to save full draft metadata (atomic_clauses, unmapped_clauses, coverage_summary, human_gate_checklist)",
    )
    p_cr.add_argument("--doc-name", action="append", default=None, help="Optional contract doc filename(s) to screen (repeatable)")
    p_cr.add_argument("--domain", default="general_audit", help="Domain tag (default: general_audit)")
    p_cr.add_argument("--hint", default=None, help="Optional human pre-input hint / focus areas")
    p_cr.add_argument("--model", default="gemini-3.1-pro-preview", help="Compiler reasoning model")
    p_cr.add_argument("--extract-model", default="gemini-3-flash-preview", help="Clause extraction model")
    p_cr.add_argument("--vision-model", default="gemini-3-flash-preview", help="Vision table transcription model")
    p_cr.add_argument("--backend", default="gemini_decision_2", help="Stage 1A page screening backend (gemini_decision_2|laya|heuristic)")
    p_cr.add_argument("--env-file", type=Path, default=None, help="Optional .env file providing GEMINI_API_KEY")
    p_cr.add_argument("--no-vision", action="store_true", help="Disable optional PDF page vision transcription")
    p_cr.add_argument("--no-second-pass", action="store_true", help="Disable adversarial 2nd-pass missed-clause hunt")
    p_cr.add_argument("--page-threshold", type=float, default=0.35, help="Stage 1A page screening threshold (default: 0.35)")

    # 11. ui
    p_ui = sub.add_parser(
        "ui",
        help="Launch the offline local web UI on 127.0.0.1 (Drop Contract -> Drop Everything Else -> Proof Packet)",
    )
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_ui.add_argument("--env-file", type=Path, default=None, help="Optional .env file providing GEMINI_API_KEY")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "health":
        report = check_health(
            ollama_url=args.ollama_url,
            s1_url=args.s1_url,
            s1_backend=args.backend,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.strict and not report["ok"]:
            return 1
        return 0

    if args.cmd == "audit-gmp":
        res = run_construction_gmp_audit(
            workspace_dir=args.workspace,
            out_path=args.out,
            laya_url=args.laya_url,
            laya_model=args.laya_model,
            s1_backend=args.backend,
            batch_size=args.batch_size,
        )
        summary = {
            "ok": True,
            "out_path": str(args.out),
            "workspace": res["workspace"],
            "runtime_cost_usd": res["runtime_cost_usd"],
            "total_findings": res["telemetry"]["total_findings"],
            "total_flagged_overcharge_usd": res["telemetry"]["total_flagged_overcharge_usd"],
            "wall_clock_seconds": res["telemetry"]["wall_clock_seconds"],
            "by_trap_type": res["telemetry"]["by_trap_type"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "classify":
        text_cols = [c.strip() for c in args.col.split(",") if c.strip()]
        if args.statement and not args.choices:
            summary = score_sqlite_noul(
                db_path=args.db,
                table=args.table,
                id_col=args.id_col,
                text_cols=text_cols,
                out_col=args.out_col,
                statement=args.statement,
                where=args.where,
                limit=args.limit,
                batch_size=args.batch_size,
                base_url=args.s1_url,
                backend=args.backend,
                read_only=bool(args.read_only),
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0
        if args.choices:
            question = args.question or f"Classify this {args.table} record based on {', '.join(text_cols)}."
            summary = classify_sqlite_column(
                db_path=args.db,
                table=args.table,
                id_col=args.id_col,
                text_cols=text_cols,
                out_col=args.out_col,
                question=question,
                choices=_parse_choices(args.choices),
                prob_col=args.prob_col,
                where=args.where,
                limit=args.limit,
                batch_size=args.batch_size,
                base_url=args.s1_url,
                backend=args.backend,
                read_only=bool(args.read_only),
            )
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": "Provide either --choices 'a,b,c' (with optional --question) or --statement '...'",
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    if args.cmd == "contract-search":
        mem = TreeMemory(":memory:")
        try:
            mem.index_pages_json(args.pages)
            s1: System1Client | None = None
            s1_reranked = False
            if args.s1_rerank:
                s1 = System1Client(backend=args.backend, base_url=args.s1_url)
                s1_reranked = True
            hits = mem.search_contract(query=args.query, limit=args.limit, system1=s1)
            print(
                json.dumps(
                    {
                        "ok": True,
                        "pages_path": str(args.pages),
                        "query": args.query,
                        "s1_reranked": s1_reranked,
                        "count": len(hits),
                        "hits": hits,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        finally:
            mem.close()

    if args.cmd == "contract-page":
        mem = TreeMemory(":memory:")
        try:
            mem.index_pages_json(args.pages)
            res = mem.expand(
                page_num=args.page,
                start_line=args.start_line,
                max_lines=args.max_lines,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("ok") else 1
        finally:
            mem.close()

    if args.cmd == "run":
        if args.no_bwrap and not args.i_understand_unsandboxed:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": (
                            "Refusing to run unsandboxed: --no-bwrap requires "
                            "--i-understand-unsandboxed."
                        ),
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2

        if args.env_file:
            load_env_file_if_unset(args.env_file)

        if args.api_key:
            print(
                "WARNING: Passing --api-key on the command line leaks credentials via process argv "
                "(ps/proc). Prefer HARNESS_LLM_API_KEY / OPENAI_API_KEY env vars or --env-file.",
                file=sys.stderr,
            )
        resolved_api_key = (
            args.api_key
            or os.environ.get("HARNESS_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )

        ws = args.workspace.resolve()
        contract_pages = args.contract_pages
        if contract_pages is None and (ws / "contract_pages.json").exists():
            contract_pages = ws / "contract_pages.json"
        state_dir: Path | None = (
            args.state_dir.expanduser().resolve() if args.state_dir is not None else None
        )
        if state_dir is not None and state_dir.is_relative_to(ws):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": f"--state-dir ({state_dir}) must be outside workspace ({ws}).",
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2

        cfg = HarnessConfig(
            arm=args.arm,
            workspace_dir=ws,
            workspace_rw=bool(args.workspace_rw),
            state_dir=state_dir,
            contract_pages_json=contract_pages,
            max_turns=args.max_turns,
            use_bwrap=not args.no_bwrap,
            allow_unsandboxed_fallback=bool(args.no_bwrap and args.i_understand_unsandboxed),
            allow_host_network=bool(args.allow_host_network),
            s1_unix_socket=args.s1_unix_socket,
            s1_url=args.s1_url,
            s1_backend=args.s1_backend,
            pure_single_tool=not args.two_tool,
        )
        llm = OpenAICompatibleClient(
            model=args.model,
            base_url=args.base_url,
            api_key=resolved_api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        agent = HarnessAgent(cfg, llm_client=llm)
        try:
            result = agent.run(args.task, task_id=args.task_id)
            print(
                json.dumps(
                    {
                        "run_id": result.run_id,
                        "arm": result.arm,
                        "task_id": result.task_id,
                        "status": result.status,
                        "turns": result.turns,
                        "final_answer": result.final_answer,
                        "llm_stats": result.llm_stats,
                        "system1_stats": result.system1_stats,
                        "memory_stats": result.memory_stats,
                        "blocked_commands": result.blocked_commands,
                        "loop_nudges": result.loop_nudges,
                        "elapsed_ms": result.elapsed_ms,
                        "receipts_db_path": result.receipts_db_path,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        finally:
            agent.close()

    if args.cmd == "ingest":
        report = ingest_folder(
            input_dir=args.input_dir,
            output_dir=args.out,
            ocr_scanned_pdfs=not args.no_ocr,
        )
        if args.as_json:
            print(json.dumps({"ok": True, **report.to_dict()}, indent=2, ensure_ascii=False))
        else:
            s = report.stats
            print(f"Ingested {s['files_ingested']}/{s['total_files_scanned']} files from {report.input_dir}")
            print(f"  Ledger DB   : {report.ledger_db_path} ({s['table_count']} tables, {s['total_rows']} rows)")
            print(
                f"  Documents DB: {report.documents_db_path} "
                f"({s['document_count']} docs, {s['total_pages']} pages, {s['ocr_pages']} OCR)"
            )
            print(
                f"  Entity Clust: {s['entity_cluster_count']} total "
                f"({s['multi_variant_cluster_count']} multi-variant)"
            )
            print(
                f"  Data Quality: {s['total_currency_parsed']} currency, {s['total_dates_parsed']} dates, "
                f"{s['total_exact_duplicate_rows']} exact dups, "
                f"{s['total_near_duplicate_candidates']} near-dup candidates"
            )
            print(f"  Manifest    : {report.manifest_path} ({s['warning_count']} warnings)")
        return 0

    if args.cmd == "audit-rulebook":
        report = run_rulebook_audit(
            rulebook_path=args.rulebook,
            ledger_db=args.ledger,
            docs_path=args.docs,
            s1_backend=args.backend,
            env_file=args.env_file,
            max_rows=args.max_rows,
            max_cost_usd=args.max_cost_usd,
            dry_run=bool(args.dry_run),
            s1_cache_db=args.s1_cache,
        )
        outputs = render_proof_packet(report, args.out_dir)
        summary = {
            "ok": report.failed_rules_count == 0,
            "audit_id": report.audit_id,
            "rulebook_id": report.rulebook_id,
            "domain": report.domain,
            "title": report.title,
            "s1_backend": report.s1_backend,
            "dry_run": bool(args.dry_run),
            "runtime_ms": round(report.runtime_ms, 2),
            "records_scanned": report.records_scanned,
            "total_high_confidence_exposure_usd": round(report.total_high_confidence_exposure_usd, 2),
            "total_needs_review_exposure_usd": round(report.total_needs_review_exposure_usd, 2),
            "total_flagged_exposure_usd": round(report.total_flagged_exposure_usd, 2),
            "high_confidence_count": report.high_confidence_count,
            "needs_review_count": report.needs_review_count,
            "clean_count": report.clean_count,
            "verified_citations_count": report.verified_citations_count,
            "unverified_citations_count": report.unverified_citations_count,
            "failed_rules_count": report.failed_rules_count,
            "s1_calls": report.s1_calls,
            "s1_items_scored": report.s1_items_scored,
            "s1_input_tokens": report.s1_input_tokens,
            "s1_estimated_cost_usd": round(report.s1_estimated_cost_usd, 6),
            "receipt_sha256": report.receipt_sha256,
            "rule_summaries": [r.to_dict() for r in report.rule_summaries],
            "outputs": outputs,
            "proof_packet_html": outputs["html"],
            "audit_export_csv": outputs["csv"],
            "audit_report_json": outputs["json"],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if args.strict and report.failed_rules_count > 0:
            return 1
        return 0

    if args.cmd == "validate-rulebook":
        errors = validate_rulebook(args.rulebook, ledger_db=args.ledger)
        payload = {
            "ok": len(errors) == 0,
            "rulebook": str(args.rulebook),
            "ledger": str(args.ledger) if args.ledger else None,
            "error_count": len(errors),
            "errors": errors,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0 if not errors else 1

    if args.cmd == "create-rulebook":
        draft = create_rulebook_draft(
            args.docs,
            ledger_db=args.ledger,
            doc_names=args.doc_name,
            model=args.model,
            extract_model=args.extract_model,
            vision_model=args.vision_model,
            s1_backend=args.backend,
            env_file=args.env_file,
            enable_vision=not args.no_vision,
            enable_second_pass=not args.no_second_pass,
            page_threshold=args.page_threshold,
            human_preinput=args.hint,
            domain_hint=args.domain,
            out_path=args.out,
        )
        if args.report_out is not None:
            from ._util import atomic_write_text

            atomic_write_text(args.report_out, json.dumps(draft.to_dict(), indent=2, ensure_ascii=False))
        summary = {
            "ok": len(draft.validation_errors) == 0,
            "out_path": str(args.out),
            "report_out": str(args.report_out) if args.report_out else None,
            "coverage_summary": draft.coverage_summary,
            "validation_errors": draft.validation_errors,
            "human_gate_checklist": draft.human_gate_checklist,
            "unmapped_clauses": [u.to_dict() for u in draft.unmapped_clauses],
            "stats": draft.stats.to_dict(),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if not draft.validation_errors else 1

    if args.cmd == "ui":
        return serve_ui(
            host=args.host,
            port=args.port,
            env_file=args.env_file,
            open_browser=not args.no_browser,
        )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
