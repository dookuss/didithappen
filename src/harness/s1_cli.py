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
import sqlite3
import sys
import time
from typing import Any, Sequence

from .system1 import ChoiceResult, NoulResult, System1Client


def _validate_identifier(name: str) -> str:
    if not name or not all(ch.isalnum() or ch == "_" for ch in name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def _ensure_column(conn: sqlite3.Connection, table: str, col: str, col_type: str) -> None:
    cols = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()}
    if col not in cols:
        conn.execute(f'ALTER TABLE "{table}" ADD COLUMN "{col}" {col_type}')


def score_sqlite_noul(
    db_path: str,
    table: str,
    id_col: str,
    text_cols: Sequence[str],
    out_col: str,
    statement: str,
    where: str | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    base_url: str | None = None,
    backend: str = "laya",
) -> dict[str, Any]:
    """Score SQLite rows in bulk with System 1 Noul and write probabilities back."""
    table = _validate_identifier(table)
    id_col_safe = "rowid" if id_col.lower() == "rowid" else _validate_identifier(id_col)
    safe_text_cols = [_validate_identifier(c) for c in text_cols]
    out_col = _validate_identifier(out_col)

    client = System1Client(backend=backend, base_url=base_url)
    conn = sqlite3.connect(db_path)
    t0 = time.perf_counter()
    try:
        _ensure_column(conn, table, out_col, "REAL")
        select_cols = ", ".join(f'"{c}"' for c in safe_text_cols)
        id_expr = "rowid" if id_col_safe == "rowid" else f'"{id_col_safe}"'
        sql = f'SELECT {id_expr}, {select_cols} FROM "{table}"'
        if where:
            sql += f" WHERE {where}"
        if limit and limit > 0:
            sql += f" LIMIT {int(limit)}"

        rows = conn.execute(sql).fetchall()
        if not rows:
            return {"rows_scored": 0, "elapsed_ms": 0.0, "out_col": out_col}

        ids = [r[0] for r in rows]
        texts = [
            " | ".join(f"{col}: {val}" for col, val in zip(safe_text_cols, r[1:]) if val not in (None, ""))
            for r in rows
        ]
        results: list[NoulResult] = client.noul_batch(texts, statement=statement, batch_size=batch_size)
        update_sql = f'UPDATE "{table}" SET "{out_col}" = ? WHERE {id_expr} = ?'
        conn.executemany(update_sql, [(res.probability, row_id) for row_id, res in zip(ids, results)])
        conn.commit()

        probs = [r.probability for r in results]
        top_idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:5]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "rows_scored": len(results),
            "out_col": out_col,
            "mean_prob": round(sum(probs) / len(probs), 4),
            "gt_0_5": sum(1 for p in probs if p >= 0.5),
            "gt_0_8": sum(1 for p in probs if p >= 0.8),
            "elapsed_ms": round(elapsed_ms, 2),
            "top_matches": [
                {"id": ids[i], "prob": round(probs[i], 4), "text": texts[i][:120]}
                for i in top_idx
            ],
        }
    finally:
        conn.close()


def classify_sqlite_column(
    db_path: str,
    table: str,
    id_col: str,
    text_cols: Sequence[str],
    out_col: str,
    question: str,
    choices: Sequence[str] | dict[str, str],
    prob_col: str | None = None,
    where: str | None = None,
    limit: int | None = None,
    batch_size: int = 32,
    base_url: str | None = None,
    backend: str = "laya",
) -> dict[str, Any]:
    """Classify SQLite rows in bulk with System 1 Choice and write labels back."""
    table = _validate_identifier(table)
    id_col_safe = "rowid" if id_col.lower() == "rowid" else _validate_identifier(id_col)
    safe_text_cols = [_validate_identifier(c) for c in text_cols]
    out_col = _validate_identifier(out_col)
    prob_col_safe = _validate_identifier(prob_col) if prob_col else None

    client = System1Client(backend=backend, base_url=base_url)
    conn = sqlite3.connect(db_path)
    t0 = time.perf_counter()
    try:
        _ensure_column(conn, table, out_col, "TEXT")
        if prob_col_safe:
            _ensure_column(conn, table, prob_col_safe, "REAL")
        select_cols = ", ".join(f'"{c}"' for c in safe_text_cols)
        id_expr = "rowid" if id_col_safe == "rowid" else f'"{id_col_safe}"'
        sql = f'SELECT {id_expr}, {select_cols} FROM "{table}"'
        if where:
            sql += f" WHERE {where}"
        if limit and limit > 0:
            sql += f" LIMIT {int(limit)}"

        rows = conn.execute(sql).fetchall()
        if not rows:
            return {"rows_classified": 0, "elapsed_ms": 0.0, "out_col": out_col}

        ids = [r[0] for r in rows]
        texts = [
            " | ".join(f"{col}: {val}" for col, val in zip(safe_text_cols, r[1:]) if val not in (None, ""))
            for r in rows
        ]
        results: list[ChoiceResult] = client.classify_batch(
            texts, choices=choices, question=question, batch_size=batch_size
        )
        if prob_col_safe:
            update_sql = f'UPDATE "{table}" SET "{out_col}" = ?, "{prob_col_safe}" = ? WHERE {id_expr} = ?'
            conn.executemany(
                update_sql,
                [(res.choice, res.answer_confidence, row_id) for row_id, res in zip(ids, results)],
            )
        else:
            update_sql = f'UPDATE "{table}" SET "{out_col}" = ? WHERE {id_expr} = ?'
            conn.executemany(update_sql, [(res.choice, row_id) for row_id, res in zip(ids, results)])
        conn.commit()

        counts: dict[str, int] = {}
        for r in results:
            counts[r.choice] = counts.get(r.choice, 0) + 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "rows_classified": len(results),
            "out_col": out_col,
            "label_counts": counts,
            "elapsed_ms": round(elapsed_ms, 2),
        }
    finally:
        conn.close()


def _parse_choices(raw: str) -> list[str] | dict[str, str]:
    raw = raw.strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    return [c.strip() for c in raw.split(",") if c.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness.s1_cli",
        description="Bulk local System 1 (Laya) scoring helper for sandboxed bash agents.",
    )
    parser.add_argument("--backend", default="laya", help="Backend: laya|jev|gemini_decision_2|heuristic")
    parser.add_argument("--url", default=None, help="Override System 1 base URL (default: http://127.0.0.1:8797)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="Check System 1 server health")

    p_noul = sub.add_parser("noul", help="Bulk Noul score a SQLite table column")
    p_noul.add_argument("--statement", required=True)
    p_noul.add_argument("--db", required=True)
    p_noul.add_argument("--table", required=True)
    p_noul.add_argument("--id-col", default="rowid")
    p_noul.add_argument("--text-col", required=True, help="Comma-separated column name(s) to score")
    p_noul.add_argument("--out-col", required=True)
    p_noul.add_argument("--where", default=None)
    p_noul.add_argument("--limit", type=int, default=None)
    p_noul.add_argument("--batch-size", type=int, default=32)

    p_cls = sub.add_parser("classify", help="Bulk Choice classify a SQLite table column")
    p_cls.add_argument("--question", required=True)
    p_cls.add_argument("--choices", required=True, help="Comma-separated labels OR JSON object of label->description")
    p_cls.add_argument("--db", required=True)
    p_cls.add_argument("--table", required=True)
    p_cls.add_argument("--id-col", default="rowid")
    p_cls.add_argument("--text-col", required=True)
    p_cls.add_argument("--out-col", required=True)
    p_cls.add_argument("--prob-col", default=None)
    p_cls.add_argument("--where", default=None)
    p_cls.add_argument("--limit", type=int, default=None)
    p_cls.add_argument("--batch-size", type=int, default=32)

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
