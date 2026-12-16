"""Zero-friction Tree Memory & Contract Page CLI for 1-tool sandboxed bash agents.

Allows small local models (3B-8B) operating in Pure 1-Tool Code Mode (`bash` only)
to perform lossless `tool_blobs` / Tree Memory expansion and 1-indexed Contract PDF
search/retrieval directly inside `bash` without needing a second JSON tool schema:

    python3 -m harness.memory_cli expand --blob-id blob_0001_abcdef --start-line 1 --max-lines 80
    python3 -m harness.memory_cli expand --node-id L1_e0_t1_4
    python3 -m harness.memory_cli toc
    python3 -m harness.memory_cli search-contract --query "GMP percentage mark-up"
    python3 -m harness.memory_cli read-page --page 90

Supports either:
- `--db <memory.sqlite>` (or `HARNESS_MEMORY_DB` env var, mounted read-only inside bwrap)
- `--pages <contract_pages.json>` (or `HARNESS_CONTRACT_PAGES` env var, indexed on the fly)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from .system1 import System1Client
from .tree_memory import TreeMemory


def _open_memory(db_path: str | None, pages_path: str | None) -> TreeMemory:
    resolved_db = db_path or os.environ.get("HARNESS_MEMORY_DB")
    resolved_pages = pages_path or os.environ.get("HARNESS_CONTRACT_PAGES")

    if db_path:
        p = Path(db_path)
        if not p.exists():
            raise FileNotFoundError(f"TreeMemory SQLite database not found: {p}")
        return TreeMemory(db_path=p, read_only=True)

    if pages_path:
        p = Path(pages_path)
        if not p.exists():
            raise FileNotFoundError(f"Contract pages JSON not found: {p}")
        mem = TreeMemory(":memory:")
        mem.index_pages_json(p)
        return mem

    if resolved_db and Path(resolved_db).exists():
        return TreeMemory(db_path=Path(resolved_db), read_only=True)

    if resolved_pages and Path(resolved_pages).exists():
        mem = TreeMemory(":memory:")
        mem.index_pages_json(Path(resolved_pages))
        return mem

    raise FileNotFoundError(
        "No TreeMemory database or contract_pages.json specified. "
        "Pass --db <memory.sqlite> or --pages <contract_pages.json> "
        "(or set HARNESS_MEMORY_DB / HARNESS_CONTRACT_PAGES)."
    )


def _add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--db",
        default=argparse.SUPPRESS,
        help="Path to TreeMemory SQLite DB (default: $HARNESS_MEMORY_DB)",
    )
    parser.add_argument(
        "--pages",
        default=argparse.SUPPRESS,
        help="Path to 1-indexed contract_pages.json (default: $HARNESS_CONTRACT_PAGES)",
    )
    parser.add_argument(
        "--doc-id",
        default=None,
        help="Optional contract doc_id filter",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness.memory_cli",
        description="Lossless Tree Memory, tool_blobs, and 1-indexed Contract Page CLI.",
    )
    parser.add_argument("--db", default=None, help="Path to TreeMemory SQLite DB (default: $HARNESS_MEMORY_DB)")
    parser.add_argument("--pages", default=None, help="Path to contract_pages.json (default: $HARNESS_CONTRACT_PAGES)")

    sub = parser.add_subparsers(dest="cmd", required=True)

    # expand
    p_exp = sub.add_parser("expand", help="Lossless verbatim expansion of a blob_id, node_id, or page")
    _add_source_args(p_exp)
    p_exp.add_argument("--blob-id", default=None, help="Exact blob_id from truncated bash output")
    p_exp.add_argument("--node-id", default=None, help="Tree memory node_id (e.g. L1_e0_t1_4)")
    p_exp.add_argument("--page", "--page-num", dest="page", type=int, default=None, help="1-indexed contract page number")
    p_exp.add_argument("--start-line", type=int, default=1, help="1-indexed start line (default: 1)")
    p_exp.add_argument("--max-lines", type=int, default=80, help="Maximum lines to return (default: 80)")

    # toc
    p_toc = sub.add_parser("toc", help="List indexed contract Table of Contents articles/sections")
    _add_source_args(p_toc)
    p_toc.add_argument("--subsections", action="store_true", help="Include level-2 subsections")

    # search-contract
    p_search = sub.add_parser("search-contract", help="FTS5 (+ optional System 1) search over indexed contract pages")
    _add_source_args(p_search)
    p_search.add_argument("query_pos", nargs="?", default=None, help="Search query (positional alternative to --query)")
    p_search.add_argument("--query", "-q", default=None, help="Search query string")
    p_search.add_argument("--limit", type=int, default=6, help="Maximum hits to return (default: 6)")
    p_search.add_argument("--s1-rerank", action="store_true", help="Rerank FTS5 hits with local System 1")
    p_search.add_argument("--s1-url", default=None, help="System 1 URL override (default: $HARNESS_S1_URL or :8797)")
    p_search.add_argument("--backend", default="laya", help="System 1 backend when --s1-rerank is set")

    # read-page
    p_page = sub.add_parser("read-page", help="Read exact verbatim 1-indexed contract page text")
    _add_source_args(p_page)
    p_page.add_argument("page_pos", nargs="?", type=int, default=None, help="1-indexed page number (positional)")
    p_page.add_argument("--page", "--page-num", dest="page", type=int, default=None, help="1-indexed page number")
    p_page.add_argument("--start-line", type=int, default=1, help="1-indexed start line (default: 1)")
    p_page.add_argument("--max-lines", type=int, default=1000, help="Maximum lines to return (default: 1000)")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    # Parse allowing --db / --pages either before or after the subcommand
    args = parser.parse_args(list(argv) if argv is not None else None)
    db_path = getattr(args, "db", None)
    pages_path = getattr(args, "pages", None)
    doc_id = getattr(args, "doc_id", None)

    try:
        mem = _open_memory(db_path=db_path, pages_path=pages_path)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1

    try:
        if args.cmd == "expand":
            res = mem.expand(
                blob_id=args.blob_id,
                node_id=args.node_id,
                page_num=args.page,
                start_line=args.start_line,
                max_lines=args.max_lines,
                doc_id=doc_id,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("ok") else 1

        if args.cmd == "toc":
            articles = mem.get_contract_toc(doc_id=doc_id, include_subsections=bool(args.subsections))
            payload: dict[str, Any] = {
                "ok": True,
                "kind": "toc",
                "count": len(articles),
                "articles": articles,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.cmd == "search-contract":
            query = (args.query or args.query_pos or "").strip()
            if not query:
                print(json.dumps({"ok": False, "error": "Query is required (pass --query '...' or positional query)."}, indent=2))
                return 1
            s1: System1Client | None = None
            s1_reranked = False
            if args.s1_rerank:
                try:
                    s1 = System1Client(backend=args.backend, base_url=args.s1_url)
                    s1_reranked = True
                except Exception:
                    s1 = None
            try:
                hits = mem.search_contract(query=query, limit=args.limit, doc_id=doc_id, system1=s1)
            except Exception:
                # Graceful fallback to FTS5 BM25 if System 1 server is unreachable during reranking
                s1_reranked = False
                hits = mem.search_contract(query=query, limit=args.limit, doc_id=doc_id, system1=None)
            payload = {
                "ok": True,
                "kind": "contract_search",
                "query": query,
                "s1_reranked": s1_reranked,
                "count": len(hits),
                "hits": hits,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if args.cmd == "read-page":
            page_num = args.page if args.page is not None else args.page_pos
            if page_num is None:
                print(json.dumps({"ok": False, "error": "Page number is required (pass --page N or positional N)."}, indent=2))
                return 1
            res = mem.expand(
                page_num=int(page_num),
                start_line=args.start_line,
                max_lines=args.max_lines,
                doc_id=doc_id,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get("ok") else 1

        return 1
    finally:
        mem.close()


if __name__ == "__main__":
    raise SystemExit(main())
