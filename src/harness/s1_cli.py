"""Zero-friction System 1 bulk CLI & importable helper for sandboxed bash agents.

Allows a small LLM running inside Arm 3's `bash` sandbox to invoke local CUDA Laya
(:8797) in bulk directly from shell commands or short Python scripts, e.g.:

    python3 -m harness.s1_cli noul \
        --statement "This line item describes mobilization or general conditions markup." \
        --db work.sqlite --table txdot_construction_line_items \
        --id-col rowid --text-col bid_item_description --out-col s1_mob_prob

    python3 -m harness.s1_cli classify \
        --question "What trade category is this?" \
        --choices "concrete,electrical,plumbing,mobilization,other" \
        --db work.sqlite --table items --id-col id --text-col desc --out-col trade
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from typing import Any, Sequence

from ._util import open_readonly_sqlite, set_query_deadline, set_readonly_authorizer
from .system1 import ChoiceResult, NoulResult, System1Client


_RE_WHERE_FORBIDDEN = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|VACUUM|PRAGMA|REINDEX|UNION|INTERSECT|EXCEPT)\b",
    re.IGNORECASE,
)


def _validate_identifier(name: str) -> str:
    if not name or not all(ch.isalnum() or ch == "_" for ch in name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def _validate_where_clause(where: str | None) -> str | None:
    if not where or not str(where).strip():
        return None
    frag = str(where).strip()
    if ";" in frag:
        raise ValueError("Semicolons are not permitted in --where clause.")
    # Strip string literals & comments in a single pass before checking forbidden keywords
    out: list[str] = []
    i = 0
    n = len(frag)
    while i < n:
        ch = frag[i]
        if ch == "-" and i + 1 < n and frag[i + 1] == "-":
            while i < n and frag[i] != "\n":
                i += 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and frag[i + 1] == "*":
            i += 2
            while i + 1 < n and not (frag[i] == "*" and frag[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
        elif ch == "'":
            i += 1
            while i < n:
                if frag[i] == "'":
                    if i + 1 < n and frag[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append("''")
        else:
            out.append(ch)
            i += 1
    cleaned = "".join(out)
    if ";" in cleaned or _RE_WHERE_FORBIDDEN.search(cleaned):
        raise ValueError(f"Forbidden SQL construct in --where clause: {frag[:120]}")
    return frag


def _table_has_rowid(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT type, sql FROM sqlite_master WHERE type IN ('table', 'view') AND name = ?",
        (table,),
    ).fetchone()
    if not row:
        return False
    if str(row[0]).lower() != "table":
        return False
    ddl = str(row[1] or "")
    if re.search(r"\bWITHOUT\s+ROWID\b", ddl, re.IGNORECASE):
        return False
    try:
        conn.execute(f'SELECT rowid FROM "{table}" LIMIT 0').fetchall()
        return True
    except sqlite3.OperationalError:
        return False


def _ensure_column(conn: sqlite3.Connection, table: str, col: str, col_type: str) -> None:
    cols = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()}
    if col not in cols:
        conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" {col_type}')


def _select_rows_safely(
    conn: sqlite3.Connection,
    table: str,
    id_col_safe: str,
    safe_text_cols: Sequence[str],
    where: str | None,
    limit: int | None,
    *,
    has_rowid: bool,
    keep_authorizer: bool,
) -> list[tuple[Any, ...]]:
    where_safe = _validate_where_clause(where)
    select_cols = ", ".join(f'"{c}"' for c in safe_text_cols)
    id_expr = "rowid" if id_col_safe == "rowid" else f'"{id_col_safe}"'
    if has_rowid and id_col_safe != "rowid":
        sql = f'SELECT rowid, {id_expr}, {select_cols} FROM "{table}"'
    else:
        sql = f'SELECT {id_expr}, {id_expr}, {select_cols} FROM "{table}"'
    if where_safe:
        sql += f" WHERE ({where_safe})"
    if limit and limit > 0:
        sql += f" LIMIT {int(limit)}"

    set_readonly_authorizer(conn, allowed_tables={table})
    set_query_deadline(conn)
    try:
        return [tuple(r) for r in conn.execute(sql).fetchall()]
    finally:
        set_query_deadline(conn, None)
        if not keep_authorizer:
            conn.set_authorizer(None)


def score_sqlite_noul(
    db_path: str,
    table: str,
    id_col: str,
    text_cols: Sequence[str],
    out_col: str | None,
    statement: str,
    where: str | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    base_url: str | None = None,
    backend: str = "laya",
    read_only: bool = False,
) -> dict[str, Any]:
    """Score SQLite rows in bulk with System 1 Noul (and optionally write probabilities back)."""
    table = _validate_identifier(table)
    id_col_safe = "rowid" if id_col.lower() == "rowid" else _validate_identifier(id_col)
    safe_text_cols = [_validate_identifier(c) for c in text_cols]
    out_col_safe = _validate_identifier(out_col) if out_col else None
    if not read_only and not out_col_safe:
        raise ValueError("out_col is required unless read_only=True.")

    bname = (backend or os.environ.get("HARNESS_S1_BACKEND") or "laya").strip().lower()
    resolved_url = base_url if (base_url is not None and bname == "laya") else (base_url if base_url else None)
    client = System1Client(backend=bname, base_url=resolved_url)
    conn = (
        open_readonly_sqlite(db_path, allowed_tables={table})
        if read_only
        else sqlite3.connect(db_path)
    )
    t0 = time.perf_counter()
    try:
        has_rowid = _table_has_rowid(conn, table)
        if not read_only and out_col_safe:
            _ensure_column(conn, table, out_col_safe, "REAL")
        rows = _select_rows_safely(
            conn,
            table,
            id_col_safe,
            safe_text_cols,
            where,
            limit,
            has_rowid=has_rowid,
            keep_authorizer=read_only,
        )
        if not rows:
            return {
                "rows_scored": 0,
                "elapsed_ms": 0.0,
                "out_col": out_col_safe,
                "read_only": read_only,
            }

        write_keys = [r[0] for r in rows]
        ids = [r[1] for r in rows]
        texts = [
            " | ".join(f"{col}: {val}" for col, val in zip(safe_text_cols, r[2:]) if val not in (None, ""))
            for r in rows
        ]
        results: list[NoulResult] = client.noul_batch(texts, statement=statement, batch_size=batch_size)

        skipped_null_ids = 0
        if not read_only and out_col_safe:
            use_rowid_update = has_rowid or id_col_safe == "rowid"
            key_expr = "rowid" if use_rowid_update else f'"{id_col_safe}"'
            update_sql = f'UPDATE "{table}" SET "{out_col_safe}" = ? WHERE {key_expr} = ?'
            params: list[tuple[float, Any]] = []
            for wkey, res in zip(write_keys, results):
                if wkey is None:
                    skipped_null_ids += 1
                    continue
                params.append((res.probability, wkey))
            if params:
                conn.executemany(update_sql, params)
                conn.commit()

        probs = [r.probability for r in results]
        top_idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary: dict[str, Any] = {
            "rows_scored": len(results),
            "out_col": out_col_safe,
            "read_only": read_only,
            "skipped_null_ids": skipped_null_ids,
            "mean_prob": round(sum(probs) / len(probs), 4),
            "gt_0_5": sum(1 for p in probs if p >= 0.5),
            "gt_0_8": sum(1 for p in probs if p >= 0.8),
            "elapsed_ms": round(elapsed_ms, 2),
            "top_matches": [
                {"id": ids[i], "prob": round(probs[i], 4), "text": texts[i][:120]}
                for i in top_idx
            ],
        }
        if read_only:
            summary["scores"] = [
                {"id": ids[i], "probability": round(probs[i], 4), "confidence": round(results[i].confidence, 4)}
                for i in range(len(results))
            ]
        return summary
    finally:
        conn.close()


def classify_sqlite_column(
    db_path: str,
    table: str,
    id_col: str,
    text_cols: Sequence[str],
    out_col: str | None,
    question: str,
    choices: Sequence[str] | dict[str, str],
    prob_col: str | None = None,
    where: str | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    base_url: str | None = None,
    backend: str = "laya",
    read_only: bool = False,
) -> dict[str, Any]:
    """Classify SQLite rows in bulk with System 1 Choice (and optionally write labels back)."""
    table = _validate_identifier(table)
    id_col_safe = "rowid" if id_col.lower() == "rowid" else _validate_identifier(id_col)
    safe_text_cols = [_validate_identifier(c) for c in text_cols]
    out_col_safe = _validate_identifier(out_col) if out_col else None
    prob_col_safe = _validate_identifier(prob_col) if prob_col else None
    if not read_only and not out_col_safe:
        raise ValueError("out_col is required unless read_only=True.")

    bname = (backend or os.environ.get("HARNESS_S1_BACKEND") or "laya").strip().lower()
    resolved_url = base_url if (base_url is not None and bname == "laya") else (base_url if base_url else None)
    client = System1Client(backend=bname, base_url=resolved_url)
    conn = (
        open_readonly_sqlite(db_path, allowed_tables={table})
        if read_only
        else sqlite3.connect(db_path)
    )
    t0 = time.perf_counter()
    try:
        has_rowid = _table_has_rowid(conn, table)
        if not read_only and out_col_safe:
            _ensure_column(conn, table, out_col_safe, "TEXT")
            if prob_col_safe:
                _ensure_column(conn, table, prob_col_safe, "REAL")
        rows = _select_rows_safely(
            conn,
            table,
            id_col_safe,
            safe_text_cols,
            where,
            limit,
            has_rowid=has_rowid,
            keep_authorizer=read_only,
        )
        if not rows:
            return {
                "rows_classified": 0,
                "elapsed_ms": 0.0,
                "out_col": out_col_safe,
                "read_only": read_only,
            }

        write_keys = [r[0] for r in rows]
        ids = [r[1] for r in rows]
        texts = [
            " | ".join(f"{col}: {val}" for col, val in zip(safe_text_cols, r[2:]) if val not in (None, ""))
            for r in rows
        ]
        results: list[ChoiceResult] = client.classify_batch(
            texts, choices=choices, question=question, batch_size=batch_size
        )

        skipped_null_ids = 0
        if not read_only and out_col_safe:
            use_rowid_update = has_rowid or id_col_safe == "rowid"
            key_expr = "rowid" if use_rowid_update else f'"{id_col_safe}"'
            if prob_col_safe:
                update_sql = f'UPDATE "{table}" SET "{out_col_safe}" = ?, "{prob_col_safe}" = ? WHERE {key_expr} = ?'
                params3: list[tuple[str, float, Any]] = []
                for wkey, res in zip(write_keys, results):
                    if wkey is None:
                        skipped_null_ids += 1
                        continue
                    params3.append((res.choice, res.answer_confidence, wkey))
                if params3:
                    conn.executemany(update_sql, params3)
            else:
                update_sql = f'UPDATE "{table}" SET "{out_col_safe}" = ? WHERE {key_expr} = ?'
                params2: list[tuple[str, Any]] = []
                for wkey, res in zip(write_keys, results):
                    if wkey is None:
                        skipped_null_ids += 1
                        continue
                    params2.append((res.choice, wkey))
                if params2:
                    conn.executemany(update_sql, params2)
            conn.commit()

        counts: dict[str, int] = {}
        for r in results:
            counts[r.choice] = counts.get(r.choice, 0) + 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        summary: dict[str, Any] = {
            "rows_classified": len(results),
            "out_col": out_col_safe,
            "read_only": read_only,
            "skipped_null_ids": skipped_null_ids,
            "label_counts": counts,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        if read_only:
            summary["classifications"] = [
                {"id": ids[i], "choice": results[i].choice, "confidence": round(results[i].answer_confidence, 4)}
                for i in range(len(results))
            ]
        return summary
    finally:
        conn.close()


def _parse_choices(raw: str) -> list[str] | dict[str, str]:
    raw = raw.strip()
    if raw.startswith("{") or raw.startswith("["):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
        if isinstance(parsed, list):
            return [str(c).strip() for c in parsed if str(c).strip()]
    return [c.strip() for c in raw.split(",") if c.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness.s1_cli",
        description="Bulk System 1 (Laya / Gemini Decision 2) scoring helper for sandboxed bash agents.",
    )
    parser.add_argument(
        "--backend",
        default=os.environ.get("HARNESS_S1_BACKEND") or "laya",
        help="Backend: laya|gemini_decision_2|heuristic",
    )
    parser.add_argument("--url", default=None, help="Optional System 1 base URL override (for Laya)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Check System 1 server health")

    p_noul = sub.add_parser("noul", help="Bulk Noul score a SQLite table column")
    p_noul.add_argument("--statement", required=True)
    p_noul.add_argument("--db", required=True)
    p_noul.add_argument("--table", required=True)
    p_noul.add_argument("--id-col", default="rowid")
    p_noul.add_argument("--text-col", required=True, help="Comma-separated column name(s) to score")
    p_noul.add_argument("--out-col", default=None, help="Output column name (required unless --read-only)")
    p_noul.add_argument("--where", default=None)
    p_noul.add_argument("--limit", type=int, default=None)
    p_noul.add_argument("--batch-size", type=int, default=32)
    p_noul.add_argument("--read-only", action="store_true", help="Open DB read-only and emit JSON without writing back")

    p_cls = sub.add_parser("classify", help="Bulk Choice classify a SQLite table column")
    p_cls.add_argument("--question", required=True)
    p_cls.add_argument("--choices", required=True, help="Comma-separated labels, JSON array, OR JSON object of label->description")
    p_cls.add_argument("--db", required=True)
    p_cls.add_argument("--table", required=True)
    p_cls.add_argument("--id-col", default="rowid")
    p_cls.add_argument("--text-col", required=True)
    p_cls.add_argument("--out-col", default=None, help="Output column name (required unless --read-only)")
    p_cls.add_argument("--prob-col", default=None)
    p_cls.add_argument("--where", default=None)
    p_cls.add_argument("--limit", type=int, default=None)
    p_cls.add_argument("--batch-size", type=int, default=32)
    p_cls.add_argument("--read-only", action="store_true", help="Open DB read-only and emit JSON without writing back")

    p_stdin = sub.add_parser("noul-stdin", help="Score lines from stdin with Noul and emit JSONL")
    p_stdin.add_argument("--statement", required=True)
    p_stdin.add_argument("--batch-size", type=int, default=32)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "health":
        client = System1Client(backend=args.backend, base_url=args.url)
        print(json.dumps(client.health(), indent=2))
        return 0

    if args.cmd == "noul":
        text_cols = [c.strip() for c in args.text_col.split(",") if c.strip()]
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
            base_url=args.url,
            backend=args.backend,
            read_only=bool(args.read_only),
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "classify":
        text_cols = [c.strip() for c in args.text_col.split(",") if c.strip()]
        summary = classify_sqlite_column(
            db_path=args.db,
            table=args.table,
            id_col=args.id_col,
            text_cols=text_cols,
            out_col=args.out_col,
            question=args.question,
            choices=_parse_choices(args.choices),
            prob_col=args.prob_col,
            where=args.where,
            limit=args.limit,
            batch_size=args.batch_size,
            base_url=args.url,
            backend=args.backend,
            read_only=bool(args.read_only),
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "noul-stdin":
        lines = [ln.rstrip("\n") for ln in sys.stdin if ln.strip()]
        client = System1Client(backend=args.backend, base_url=args.url)
        results = client.noul_batch(lines, statement=args.statement, batch_size=args.batch_size)
        for res in results:
            print(json.dumps({"item": res.item, "probability": res.probability, "confidence": res.confidence}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
