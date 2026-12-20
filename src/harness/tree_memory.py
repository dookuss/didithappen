"""Epoch-pinned O(log N) Lossless Tree Memory + PDF Page-Quote Index (SQLite).

Design goals:
1. Immutable append-only `turns` log and verbatim `tool_blobs` store: zero information loss.
2. Deterministic extractive rollups (`level >= 1`): preserves exact numbers, dollar amounts,
   percentages, dates, file paths, SQL tables, `blob_id` pointers, and clause/page citations
   without small-LLM hallucination.
3. Epoch-pinned growing hot tail (`branch_factor=4`): completed epoch rollups stay frozen
   and active epoch turns only append, keeping serialized prompt prefixes byte-identical
   across turns to preserve local `llama.cpp` / `ollama` KV-cache.
4. Lossless `expand(blob_id=..., node_id=..., page_num=..., start_line=..., max_lines=...)`
   retrieval for any blob, rolled-up tree node, or 1-indexed contract page.
5. Contract / Document Page Index (`index_pages_json`): hierarchical Article/Section tree
   plus SQLite FTS5 full-text search with exact verbatim 1-indexed page citations.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, TYPE_CHECKING

from ._util import sqlite_readonly_uri

if TYPE_CHECKING:
    from .system1 import System1Client


# ---------------------------------------------------------------------------
# Deterministic extractive fact patterns (zero hallucination)
# ---------------------------------------------------------------------------

_RE_MONEY_OR_NUM = re.compile(
    r"(?:\$[0-9][0-9,]*(?:\.[0-9]+)?|\b[0-9]+(?:\.[0-9]+)?%|\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b)"
)
_RE_BLOB_ID = re.compile(r"\bblob_[0-9a-fA-F]{4,16}\b")
_RE_CLAUSE_OR_PAGE = re.compile(
    r"(?:(?i:\b(?:Article|Section|Clause)\s+\d+(?:\.\d+)*\b)|"
    r"\b[1-9]\d?\.\d{1,2}\.\d{1,2}\b|"
    r"(?i:\b(?:page|p\.)\s*\d+\b))"
)
_RE_PATH_OR_SQL = re.compile(
    r"(?:(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}|"
    r"\b(?:SELECT|FROM|JOIN|TABLE)\s+[A-Za-z_][A-Za-z0-9_]*)"
)
_RE_UPPER_KV = re.compile(
    r"\b[A-Z][A-Z0-9_]{2,}=(?:\[[^\]]{1,80}\]|\"[^\"]{1,80}\"|'[^']{1,80}'|[^\s,;)`\"']{1,80})"
)
# Generic lowercase `key=value` facts (e.g. `exact_val=V1`, `retry_limit=5`). Deliberately NOT keyed
# to any benchmark-specific needle vocabulary. The negative lookbehind skips URL query strings and
# CLI flags (`?a=b`, `--out=x`, `path/k=v`).
_RE_LOWER_KV = re.compile(
    r"(?<![\w./?&:-])[a-z][a-z0-9_]{1,40}="
    r"(?:\[[^\]]{1,80}\]|\"[^\"]{1,80}\"|'[^']{1,80}'|[^\s,;)`\"'&]{1,80})"
)
_RE_HASH_DIGEST = re.compile(r"\b(?:sha256|sha512|sha1|md5):[0-9a-fA-F]{8,64}\b", re.IGNORECASE)
_RE_HEADER_KV = re.compile(
    r"(?m)^\s*(?:[-*0-9.)\s]*`?)([A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+:\s*[^\n`\"]{2,80})"
)
_RE_COLON_KV = re.compile(
    r"(?m)^\s*[-*]?\s*([a-z][a-z0-9_]{2,30}:\s*[^\s\n`\"']{1,64})\s*$"
)
_RE_DELIM_ID = re.compile(r"\b[A-Z][A-Z0-9_-]{2,}::[A-Z0-9_-]{3,}\b")
_RE_REGEX_SPEC = re.compile(
    r"\b[A-Z]{2,}[A-Z0-9_]*\[[^\]]{1,30}\](?:\{\d+(?:,\d*)?\})?[A-Za-z0-9_-]*"
)
_RE_CODE_ID = re.compile(r"\b[A-Z]{3,}-[A-Z0-9]{2,}-[0-9]{2,}(?:-[A-Z0-9]+)*\b")
_RE_SQL_COL_CONSTRAINT = re.compile(
    r"\b[a-z_][a-z0-9_]*\s+(?:INTEGER|TEXT|REAL|BLOB|NUMERIC|VARCHAR(?:\(\d+\))?)\s+"
    r"(?:NOT\s+NULL|PRIMARY\s+KEY|UNIQUE|CHECK\s*\([^)]+\))"
    r"(?:\s+(?:NOT\s+NULL|PRIMARY\s+KEY|UNIQUE|CHECK\s*\([^)]+\)))*"
)
_RE_BACKTICK_LITERAL = re.compile(r"`([^`\n]{6,100})`")
_RE_ARTICLE_HEADING = re.compile(
    r"(?m)^\s*(Article\s+(\d+)\.?\s+[^\n.]{3,90}?)(?:\.{3,}\s*\d+|\s*$)"
)
_RE_SECTION_HEADING = re.compile(
    r"(?m)^\s*(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s+([A-Z][^\n]{2,80}?)(?:\.|\s*$)"
)
_SHELL_PREFIXES = (
    "python",
    "bash",
    "sh ",
    "cat ",
    "grep ",
    "rg ",
    "awk ",
    "sed ",
    "ls ",
    "cd ",
    "find ",
    "wc ",
    "head ",
    "tail ",
    "sqlite3 ",
)


def _dedupe_preserve(items: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = " ".join(item.split()).strip()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
        if len(out) >= limit:
            break
    return out


def _is_harness_meta_line(line: str) -> bool:
    """Return True only for harness-injected meta lines (loop nudges, System-1 notes, tool envelopes).

    Legitimate workspace content such as "deprecated" or "do not use" lines is NEVER dropped: those
    are often exactly the facts an agent must remember.
    """
    low = line.lower()
    if (
        "loop detected:" in low
        or "[system-1" in low
        or '"name": "bash"' in low
        or '"tool": "bash"' in low
    ):
        return True
    return False


# Backward-compatible alias (no longer filters "deprecated"/"do not use" content)
_is_meta_or_deprecated_line = _is_harness_meta_line


def _clean_leaf_text(role: str, content: str, tool_name: str | None = None) -> str:
    """Produce a clean, plain-text fact line without JSON tool envelopes or shell prefixes."""
    raw = (content or "").strip()
    if not raw:
        return ""

    # Skip pure JSON tool-call envelopes in summaries (the tool output & final answer carry the facts)
    if role == "assistant":
        stripped = raw
        if stripped.startswith("```"):
            inner = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", stripped, flags=re.DOTALL).strip()
        else:
            inner = stripped
        if inner.startswith(("{", "[")):
            try:
                parsed = json.loads(inner)
                objs = parsed if isinstance(parsed, list) else [parsed]
                if objs and all(isinstance(o, dict) and (o.get("tool") or o.get("name")) for o in objs):
                    return ""
            except Exception:
                pass
        return _compact_line(raw, 160)

    if role == "tool":
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        body_lines = lines[1:] if (lines and lines[0].startswith("[exit_code=")) else lines
        useful = [
            ln for ln in body_lines
            if not ln.startswith("[stderr]") and not _is_harness_meta_line(ln)
        ]
        if not useful:
            return ""
        return _compact_line(" | ".join(useful[:2]), 150)

    if role == "user":
        if raw.startswith("Loop detected:") or raw.startswith("[SYSTEM-1"):
            return ""
        return _compact_line(raw, 140)

    return _compact_line(raw, 140)


def extract_deterministic_facts(text: str, extra_blobs: list[str] | None = None) -> dict[str, list[str]]:
    """Deterministically extract exact key-values, numbers, citations, paths/tables, and blob IDs."""
    blobs = list(extra_blobs or []) + _RE_BLOB_ID.findall(text)
    nums = _RE_MONEY_OR_NUM.findall(text)
    clauses = _RE_CLAUSE_OR_PAGE.findall(text)
    paths_sql = _RE_PATH_OR_SQL.findall(text)

    # Filter out harness meta lines before extracting canonical key-value specs
    clean_lines = [ln for ln in (text or "").splitlines() if not _is_harness_meta_line(ln)]
    clean_text = "\n".join(clean_lines)

    kvs: list[str] = []
    kvs.extend(_RE_UPPER_KV.findall(clean_text))
    kvs.extend(_RE_LOWER_KV.findall(clean_text))
    kvs.extend(_RE_HASH_DIGEST.findall(clean_text))
    kvs.extend(m.strip().rstrip("`") for m in _RE_HEADER_KV.findall(clean_text))
    kvs.extend(_RE_DELIM_ID.findall(clean_text))
    kvs.extend(_RE_REGEX_SPEC.findall(clean_text))
    kvs.extend(_RE_CODE_ID.findall(clean_text))
    kvs.extend(_RE_SQL_COL_CONSTRAINT.findall(clean_text))
    kvs.extend(_RE_COLON_KV.findall(clean_text))
    for bt in _RE_BACKTICK_LITERAL.findall(clean_text):
        val = bt.strip()
        low = val.lower()
        if any(low.startswith(p) for p in _SHELL_PREFIXES):
            continue
        if "/" in val and val.rsplit(".", 1)[-1].lower() in ("md", "sql", "txt", "log", "py", "json", "csv"):
            continue
        if any(ch in val for ch in ("=", ":", "::", "[", "{", "_")):
            kvs.append(val)

    return {
        "key_values": _dedupe_preserve(kvs, 24),
        "blob_ids": _dedupe_preserve(blobs, 16),
        "numbers": _dedupe_preserve(nums, 20),
        "citations": _dedupe_preserve(clauses, 16),
        "refs": _dedupe_preserve(paths_sql, 12),
    }


def _compact_line(text: str, max_len: int = 180) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _sanitize_fts_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+(?:\.[0-9]+)*", query or "")
    cleaned = [t for t in tokens if len(t) >= 2]
    if not cleaned:
        return '""'
    # Quote each token to avoid FTS5 syntax errors on dots/operators
    return " ".join(f'"{t}"' for t in cleaned[:12])


def _sanitize_fts_or_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_]+(?:\.[0-9]+)*", query or "")
    cleaned = [t for t in tokens if len(t) >= 2]
    if not cleaned:
        return '""'
    return " OR ".join(f'"{t}"' for t in cleaned[:12])


# ---------------------------------------------------------------------------
# TreeMemory class
# ---------------------------------------------------------------------------


class TreeMemory:
    """SQLite-backed Epoch-Pinned O(log N) Lossless Tree Memory + Contract Page Index."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        branch_factor: int = 4,
        read_only: bool = False,
        tree_activate_tokens: int = 0,
    ) -> None:
        self.db_path = str(db_path)
        self.branch_factor = max(2, int(branch_factor))
        self.read_only = bool(read_only)
        self.tree_activate_tokens = max(0, int(tree_activate_tokens))
        self._tree_view_active: bool = False
        if self.read_only:
            if self.db_path == ":memory:":
                raise ValueError("Cannot open ':memory:' TreeMemory in read_only mode.")
            self.conn = self._connect_readonly(self.db_path)
        else:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            if self.db_path != ":memory:":
                self.conn.execute("PRAGMA journal_mode=WAL;")
            self.conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_schema()
        self._branch_start_turn_id: int = 0
        self._branch_start_epoch: int = 0
        self._load_branch_meta()
        self._current_epoch = max(self._load_current_epoch(), self._branch_start_epoch)
        self._blob_counter = self._load_blob_counter()

    @staticmethod
    def _connect_readonly(db_path: str) -> sqlite3.Connection:
        """Open a SQLite TreeMemory DB strictly read-only via a properly URI-encoded `mode=ro` URI.

        There is deliberately NO silent `immutable=1` fallback: immutable mode disables locking and
        change detection, so a concurrently-written DB could be read torn/corrupt without error.
        """
        conn = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        except Exception:
            conn.close()
            raise
        return conn

    def _load_branch_meta(self) -> None:
        """Load persisted fresh-branch boundaries from SQLite metadata (if present)."""
        try:
            rows = self.conn.execute(
                "SELECT key, value FROM memory_meta WHERE key IN ('branch_start_turn_id', 'branch_start_epoch')"
            ).fetchall()
        except sqlite3.OperationalError:
            return
        for r in rows:
            try:
                val = int(r["value"])
            except (TypeError, ValueError):
                continue
            if r["key"] == "branch_start_turn_id":
                self._branch_start_turn_id = max(0, val)
            elif r["key"] == "branch_start_epoch":
                self._branch_start_epoch = max(0, val)

    def _save_branch_meta(self) -> None:
        if self.read_only:
            return
        self.conn.executemany(
            "INSERT OR REPLACE INTO memory_meta (key, value) VALUES (?, ?)",
            [
                ("branch_start_turn_id", str(self._branch_start_turn_id)),
                ("branch_start_epoch", str(self._branch_start_epoch)),
            ],
        )
        self.conn.commit()

    @property
    def branch_start_turn_id(self) -> int:
        return self._branch_start_turn_id

    def checkpoint(self) -> None:
        """Flush WAL frames into the main SQLite file so read-only bwrap readers see all writes."""
        if not self.read_only and self.db_path != ":memory:":
            try:
                self.conn.commit()
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.OperationalError:
                pass

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS turns (
                turn_id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_name TEXT,
                blob_id TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tool_blobs (
                blob_id TEXT PRIMARY KEY,
                turn_id INTEGER,
                command TEXT,
                content TEXT NOT NULL,
                byte_len INTEGER NOT NULL,
                line_count INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tree_nodes (
                node_id TEXT PRIMARY KEY,
                level INTEGER NOT NULL,
                epoch_id INTEGER NOT NULL,
                parent_id TEXT,
                start_turn INTEGER NOT NULL,
                end_turn INTEGER NOT NULL,
                summary TEXT NOT NULL,
                facts_json TEXT NOT NULL DEFAULT '{}',
                blob_ids_json TEXT NOT NULL DEFAULT '[]',
                token_est INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_turns_epoch ON turns(epoch_id, turn_id);
            CREATE INDEX IF NOT EXISTS idx_tree_level_parent ON tree_nodes(level, parent_id, start_turn);

            CREATE TABLE IF NOT EXISTS contract_docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_path TEXT,
                page_count INTEGER NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS contract_pages (
                doc_id TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                printed_page TEXT,
                text TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                PRIMARY KEY (doc_id, page_number)
            );

            CREATE TABLE IF NOT EXISTS contract_sections (
                section_id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                parent_id TEXT,
                level INTEGER NOT NULL,
                heading TEXT NOT NULL,
                article_num TEXT,
                start_page INTEGER NOT NULL,
                end_page INTEGER NOT NULL,
                preview TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_contract_sections_doc ON contract_sections(doc_id, start_page);

            CREATE VIRTUAL TABLE IF NOT EXISTS contract_pages_fts USING fts5(
                doc_id UNINDEXED,
                page_number UNINDEXED,
                printed_page UNINDEXED,
                text
            );

            CREATE TABLE IF NOT EXISTS memory_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def _load_current_epoch(self) -> int:
        row = self.conn.execute("SELECT MAX(epoch_id) AS e FROM turns").fetchone()
        if row is None or row["e"] is None:
            return 0
        max_epoch = int(row["e"])
        # If this epoch was already rolled into a level>=1 node, advance
        rolled = self.conn.execute(
            "SELECT 1 FROM tree_nodes WHERE level >= 1 AND epoch_id = ? LIMIT 1",
            (max_epoch,),
        ).fetchone()
        return max_epoch + 1 if rolled else max_epoch

    def _load_blob_counter(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) AS c FROM tool_blobs").fetchone()
        return int(row["c"]) if row else 0

    @property
    def current_epoch(self) -> int:
        return self._current_epoch

    # ------------------------------------------------------------------
    # Lossless Tool Blobs
    # ------------------------------------------------------------------

    def store_blob(
        self,
        content: str,
        command: str = "",
        turn_id: int | None = None,
    ) -> dict[str, Any]:
        """Store verbatim tool output losslessly in SQLite `tool_blobs`."""
        raw_bytes = content.encode("utf-8", errors="replace")
        sha = hashlib.sha256(raw_bytes).hexdigest()
        self._blob_counter += 1
        blob_id = f"blob_{self._blob_counter:04d}_{sha[:6]}"
        line_count = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        if not content:
            line_count = 0
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO tool_blobs (blob_id, turn_id, command, content, byte_len, line_count, sha256, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (blob_id, turn_id, command, content, len(raw_bytes), line_count, sha, now),
        )
        self.conn.commit()
        return {
            "blob_id": blob_id,
            "byte_len": len(raw_bytes),
            "line_count": line_count,
            "sha256": sha,
        }

    def get_blob(self, blob_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM tool_blobs WHERE blob_id = ?", (blob_id,)
        ).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Immutable Turn Log + Epoch-Pinned O(log N) Hierarchical Rollups
    # ------------------------------------------------------------------

    def add_turn(
        self,
        role: str,
        content: str,
        tool_name: str | None = None,
        blob_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append an immutable turn. Rolls over the previous epoch ONLY once hot tail reaches B."""
        hot_count = self.conn.execute(
            "SELECT COUNT(*) AS c FROM turns WHERE epoch_id = ?",
            (self._current_epoch,),
        ).fetchone()["c"]
        if hot_count >= self.branch_factor:
            self._seal_epoch(self._current_epoch)
            self._current_epoch += 1

        now = time.time()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        cur = self.conn.execute(
            """
            INSERT INTO turns (epoch_id, role, content, tool_name, blob_id, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (self._current_epoch, role, content, tool_name, blob_id, meta_json, now),
        )
        turn_id = int(cur.lastrowid)

        # Create level=0 immutable leaf node for this turn
        facts = extract_deterministic_facts(content, extra_blobs=[blob_id] if blob_id else None)
        leaf_id = f"L0_t{turn_id}"
        summary = _clean_leaf_text(role=role, content=content, tool_name=tool_name)
        facts["highlights"] = [summary] if summary else []
        self.conn.execute(
            """
            INSERT INTO tree_nodes (
                node_id, level, epoch_id, parent_id, start_turn, end_turn,
                summary, facts_json, blob_ids_json, token_est, created_at
            )
            VALUES (?, 0, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                leaf_id,
                self._current_epoch,
                turn_id,
                turn_id,
                summary,
                json.dumps(facts, ensure_ascii=False),
                json.dumps(facts["blob_ids"], ensure_ascii=False),
                _estimate_tokens(summary),
                now,
            ),
        )
        self.conn.commit()
        return turn_id

    def _build_extractive_summary(
        self,
        level: int,
        start_turn: int,
        end_turn: int,
        children: list[sqlite3.Row],
    ) -> tuple[str, dict[str, list[str]], list[str]]:
        """Deterministic extractive rollup: compact plain-text bullet facts with zero JSON envelopes."""
        all_kvs: list[str] = []
        all_blobs: list[str] = []
        all_nums: list[str] = []
        all_cites: list[str] = []
        all_refs: list[str] = []
        all_highlights: list[str] = []

        for ch in children:
            facts = json.loads(ch["facts_json"] or "{}")
            all_kvs.extend(facts.get("key_values") or [])
            all_blobs.extend(facts.get("blob_ids") or [])
            all_nums.extend(facts.get("numbers") or [])
            all_cites.extend(facts.get("citations") or [])
            all_refs.extend(facts.get("refs") or [])
            ch_hl = facts.get("highlights") or []
            if ch_hl:
                all_highlights.extend(ch_hl)
            elif ch["summary"]:
                all_highlights.append(_compact_line(ch["summary"], 140))

        # Keep concise non-redundant plain-text highlights
        clean_hl = _dedupe_preserve([h for h in all_highlights if h], limit=3)

        merged_facts = {
            "key_values": _dedupe_preserve(all_kvs, 32),
            "blob_ids": _dedupe_preserve(all_blobs, 20),
            "numbers": _dedupe_preserve(all_nums, 20),
            "citations": _dedupe_preserve(all_cites, 16),
            "refs": _dedupe_preserve(all_refs, 12),
            "highlights": clean_hl,
        }

        parts = [f"Turns {start_turn}-{end_turn}:"]
        if merged_facts["key_values"]:
            parts.append("- Key facts: " + "; ".join(merged_facts["key_values"][:24]))
        for h in clean_hl:
            parts.append(f"- {_compact_line(h, 150)}")
        if merged_facts["numbers"]:
            parts.append("- Figures: " + ", ".join(merged_facts["numbers"][:10]))
        if merged_facts["citations"]:
            parts.append("- Citations: " + ", ".join(merged_facts["citations"][:8]))
        if merged_facts["refs"]:
            parts.append("- Files/SQL: " + ", ".join(merged_facts["refs"][:6]))
        if merged_facts["blob_ids"]:
            parts.append("- Blobs: " + ", ".join(merged_facts["blob_ids"][:8]))

        summary = "\n".join(parts)
        return summary, merged_facts, merged_facts["blob_ids"]

    def _seal_epoch(self, epoch_id: int) -> str | None:
        """Roll all level-0 leaves in `epoch_id` into one level-1 node, then cascade O(log N)."""
        leaves = self.conn.execute(
            """
            SELECT * FROM tree_nodes
            WHERE level = 0 AND epoch_id = ? AND parent_id IS NULL
            ORDER BY start_turn ASC
            """,
            (epoch_id,),
        ).fetchall()
        if not leaves:
            return None

        start_turn = int(leaves[0]["start_turn"])
        end_turn = int(leaves[-1]["end_turn"])
        node_id = f"L1_e{epoch_id}_t{start_turn}_{end_turn}"
        summary, facts, blob_ids = self._build_extractive_summary(1, start_turn, end_turn, leaves)
        now = time.time()

        self.conn.execute(
            """
            INSERT INTO tree_nodes (
                node_id, level, epoch_id, parent_id, start_turn, end_turn,
                summary, facts_json, blob_ids_json, token_est, created_at
            )
            VALUES (?, 1, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node_id,
                epoch_id,
                start_turn,
                end_turn,
                summary,
                json.dumps(facts, ensure_ascii=False),
                json.dumps(blob_ids, ensure_ascii=False),
                _estimate_tokens(summary),
                now,
            ),
        )
        leaf_ids = [(node_id, ch["node_id"]) for ch in leaves]
        self.conn.executemany("UPDATE tree_nodes SET parent_id = ? WHERE node_id = ?", leaf_ids)
        self.conn.commit()

        self._cascade_rollups(level=1)
        return node_id

    def _cascade_rollups(self, level: int) -> None:
        """Maintain O(log_B N) frontier: whenever B orphan nodes exist at `level`, merge to `level+1`.

        Only nodes belonging to the ACTIVE branch (`start_turn >= branch_start_turn_id`) are
        eligible. Pre-branch nodes stay sealed as archived history; mixing them into a new parent
        would yield a node whose `start_turn` precedes the branch boundary, which the renderer then
        filters out, silently dropping Branch-2 history from the prompt.
        """
        while True:
            orphans = self.conn.execute(
                """
                SELECT * FROM tree_nodes
                WHERE level = ? AND parent_id IS NULL AND start_turn >= ?
                ORDER BY start_turn ASC
                """,
                (level, self._branch_start_turn_id),
            ).fetchall()
            if len(orphans) < self.branch_factor:
                break
            group = orphans[: self.branch_factor]
            start_turn = int(group[0]["start_turn"])
            end_turn = int(group[-1]["end_turn"])
            end_epoch = int(group[-1]["epoch_id"])
            next_level = level + 1
            parent_id = f"L{next_level}_t{start_turn}_{end_turn}"
            summary, facts, blob_ids = self._build_extractive_summary(
                next_level, start_turn, end_turn, group
            )
            now = time.time()
            self.conn.execute(
                """
                INSERT INTO tree_nodes (
                    node_id, level, epoch_id, parent_id, start_turn, end_turn,
                    summary, facts_json, blob_ids_json, token_est, created_at
                )
                VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parent_id,
                    next_level,
                    end_epoch,
                    start_turn,
                    end_turn,
                    summary,
                    json.dumps(facts, ensure_ascii=False),
                    json.dumps(blob_ids, ensure_ascii=False),
                    _estimate_tokens(summary),
                    now,
                ),
            )
            self.conn.executemany(
                "UPDATE tree_nodes SET parent_id = ? WHERE node_id = ?",
                [(parent_id, ch["node_id"]) for ch in group],
            )
            self.conn.commit()
            level = next_level

    # ------------------------------------------------------------------
    # Epoch-Pinned Context Rendering (KV-cache friendly!)
    # ------------------------------------------------------------------

    def get_frontier_nodes(self) -> list[dict[str, Any]]:
        """Return top-level rolled-up tree nodes (level >= 1, parent_id IS NULL) in chronological order."""
        rows = self.conn.execute(
            """
            SELECT * FROM tree_nodes
            WHERE level >= 1 AND parent_id IS NULL
            ORDER BY start_turn ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_turns(self) -> list[dict[str, Any]]:
        """Return every immutable turn stored in SQLite in chronological order."""
        rows = self.conn.execute(
            """
            SELECT * FROM turns
            ORDER BY turn_id ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_hot_tail_turns(self, keep_prev_epochs: int = 0) -> list[dict[str, Any]]:
        """Return turns in the current active epoch (and optionally `keep_prev_epochs` prior epochs)."""
        min_epoch = max(0, self._current_epoch - max(0, int(keep_prev_epochs)))
        rows = self.conn.execute(
            """
            SELECT * FROM turns
            WHERE epoch_id >= ?
            ORDER BY turn_id ASC
            """,
            (min_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _format_turn_message(t: dict[str, Any]) -> dict[str, str]:
        role = t["role"]
        content = t["content"]
        if role not in ("user", "assistant", "system"):
            # Normalize tool observations into deterministic user blocks for universal OpenAI compatibility
            tool_label = t["tool_name"] or role
            content = f"[TOOL_RESULT:{tool_label}]\n{content}"
            role = "user"
        return {"role": role, "content": content}

    def estimate_raw_turn_tokens(self) -> int:
        """Estimate total tokens across all verbatim turns stored in SQLite."""
        total = 0
        for t in self.get_all_turns():
            msg = self._format_turn_message(t)
            total += _estimate_tokens(msg["content"]) + 4
        return total

    def start_fresh_branch(self) -> int:
        """Start a fresh active context branch without deleting immutable SQLite history.

        Subsequent calls to `render_pinned_messages` only include turns added from this
        point onward, while all prior turns and `tool_blobs` remain losslessly archived.
        """
        row = self.conn.execute("SELECT COALESCE(MAX(turn_id), 0) FROM turns").fetchone()
        next_turn_id = int(row[0] or 0) + 1
        self._current_epoch += 1
        self._branch_start_turn_id = next_turn_id
        self._branch_start_epoch = self._current_epoch
        self._save_branch_meta()
        return next_turn_id

    def render_pinned_messages(
        self,
        single_tool_cli: bool = False,
        base_tokens: int = 0,
        tree_activate_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """Render budget-gated lossless pass-through OR epoch-pinned O(log N) tree frontier.

        While `base_tokens + raw_turn_tokens <= threshold` (when `threshold > 0`), returns all
        verbatim turns in append-only order so short/medium tasks enjoy 100% lossless verbatim
        context and near-100% local KV-cache prefix reuse. Once raw context exceeds `threshold`
        (or when `threshold == 0`), seamlessly switches to the pre-built O(log N) lossless tree
        frontier + epoch-pinned growing hot tail.
        """
        threshold = (
            self.tree_activate_tokens
            if tree_activate_tokens is None
            else max(0, int(tree_activate_tokens))
        )
        if threshold > 0:
            all_turns = [
                t for t in self.get_all_turns() if int(t["turn_id"]) >= self._branch_start_turn_id
            ]
            formatted_all = [self._format_turn_message(t) for t in all_turns]
            raw_turn_tokens = sum(_estimate_tokens(m["content"]) + 4 for m in formatted_all)
            if (max(0, int(base_tokens)) + raw_turn_tokens) <= threshold:
                self._tree_view_active = False
                return formatted_all

        self._tree_view_active = True
        messages: list[dict[str, str]] = []
        # Keep the immediately preceding completed epoch verbatim in the hot tail so a model
        # never wakes up with 0 recent messages right after an epoch boundary.
        min_hot_epoch = max(self._branch_start_epoch, self._current_epoch - 1)
        frontier = [
            n
            for n in self.get_frontier_nodes()
            if int(n["start_turn"]) >= self._branch_start_turn_id
            and not (int(n["level"]) == 1 and int(n["epoch_id"]) >= min_hot_epoch)
        ]
        if frontier:
            blocks = [node["summary"] for node in frontier]
            tree_msg = "Notes from earlier turns:\n" + "\n\n".join(blocks)
            messages.append({"role": "user", "content": tree_msg})

        for t in self.get_hot_tail_turns(keep_prev_epochs=1):
            if int(t["turn_id"]) >= self._branch_start_turn_id:
                messages.append(self._format_turn_message(t))
        return messages

    def render_context_text(self) -> str:
        """Single-string canonical rendering of the epoch-pinned memory prefix."""
        msgs = self.render_pinned_messages()
        return "\n\n".join(f"<{m['role']}>\n{m['content']}" for m in msgs)

    def retrieve_relevant_nodes(
        self,
        query: str,
        system1: "System1Client | None" = None,
        top_k: int = 3,
    ) -> list[tuple[dict[str, Any], float]]:
        """Rank rolled-up tree nodes against `query` using System 1 (or lexical fallback)."""
        rows = self.conn.execute(
            "SELECT * FROM tree_nodes WHERE level >= 1 ORDER BY start_turn ASC"
        ).fetchall()
        candidates = [dict(r) for r in rows]
        if not candidates:
            return []
        if system1 is not None:
            return system1.score_nodes(query, candidates)[:top_k]

        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored: list[tuple[dict[str, Any], float]] = []
        for c in candidates:
            c_tokens = set(re.findall(r"[a-z0-9_]+", c["summary"].lower()))
            overlap = len(q_tokens & c_tokens)
            score = overlap / max(1, len(q_tokens))
            scored.append((c, round(score, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        turns_n = self.conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        blobs_n = self.conn.execute("SELECT COUNT(*) FROM tool_blobs").fetchone()[0]
        blob_bytes = self.conn.execute("SELECT COALESCE(SUM(byte_len), 0) FROM tool_blobs").fetchone()[0]
        nodes_n = self.conn.execute("SELECT COUNT(*) FROM tree_nodes").fetchone()[0]
        max_level = self.conn.execute("SELECT COALESCE(MAX(level), 0) FROM tree_nodes").fetchone()[0]
        frontier_n = len(self.get_frontier_nodes())
        hot_n = len(self.get_hot_tail_turns())
        pages_n = self.conn.execute("SELECT COUNT(*) FROM contract_pages").fetchone()[0]
        sections_n = self.conn.execute("SELECT COUNT(*) FROM contract_sections").fetchone()[0]
        return {
            "turns": turns_n,
            "current_epoch": self._current_epoch,
            "branch_factor": self.branch_factor,
            "tree_activate_tokens": self.tree_activate_tokens,
            "tree_view_active": self._tree_view_active,
            "raw_turns_tokens_est": self.estimate_raw_turn_tokens(),
            "hot_tail_turns": hot_n,
            "frontier_nodes": frontier_n,
            "total_tree_nodes": nodes_n,
            "max_tree_level": max_level,
            "blobs": blobs_n,
            "blob_bytes": blob_bytes,
            "contract_pages": pages_n,
            "contract_sections": sections_n,
        }

    # ------------------------------------------------------------------
    # Lossless Expand Helper
    # ------------------------------------------------------------------

    def expand(
        self,
        blob_id: str | None = None,
        node_id: str | None = None,
        page_num: int | None = None,
        start_line: int = 1,
        max_lines: int = 100,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Lossless verbatim retrieval by `blob_id`, `node_id`, or 1-indexed `page_num`."""
        start_line = max(1, int(start_line))
        max_lines = max(1, min(1000, int(max_lines)))

        if blob_id:
            blob = self.get_blob(blob_id)
            if not blob:
                return {"ok": False, "error": f"Unknown blob_id: {blob_id}"}
            lines = blob["content"].splitlines()
            total_lines = len(lines)
            slice_lines = lines[start_line - 1 : start_line - 1 + max_lines]
            end_line = start_line + len(slice_lines) - 1 if slice_lines else start_line - 1
            return {
                "ok": True,
                "kind": "blob",
                "blob_id": blob_id,
                "command": blob["command"],
                "byte_len": blob["byte_len"],
                "total_lines": total_lines,
                "start_line": start_line,
                "end_line": end_line,
                "has_more": end_line < total_lines,
                "sha256": blob["sha256"],
                "content": "\n".join(slice_lines),
            }

        if node_id:
            node = self.conn.execute(
                "SELECT * FROM tree_nodes WHERE node_id = ?", (node_id,)
            ).fetchone()
            if not node:
                return {"ok": False, "error": f"Unknown node_id: {node_id}"}
            children = self.conn.execute(
                "SELECT node_id, level, start_turn, end_turn, summary, blob_ids_json "
                "FROM tree_nodes WHERE parent_id = ? ORDER BY start_turn ASC",
                (node_id,),
            ).fetchall()
            turns = self.conn.execute(
                "SELECT turn_id, role, tool_name, blob_id, content "
                "FROM turns WHERE turn_id BETWEEN ? AND ? ORDER BY turn_id ASC",
                (node["start_turn"], node["end_turn"]),
            ).fetchall()
            return {
                "ok": True,
                "kind": "tree_node",
                "node_id": node_id,
                "level": node["level"],
                "start_turn": node["start_turn"],
                "end_turn": node["end_turn"],
                "summary": node["summary"],
                "facts": json.loads(node["facts_json"] or "{}"),
                "blob_ids": json.loads(node["blob_ids_json"] or "[]"),
                "children": [dict(c) for c in children],
                "turns": [dict(t) for t in turns],
            }

        if page_num is not None:
            page = self.read_page(int(page_num), doc_id=doc_id)
            if not page.get("ok"):
                return page
            lines = page["text"].splitlines()
            if start_line > 1 or max_lines < len(lines):
                slice_lines = lines[start_line - 1 : start_line - 1 + max_lines]
                page["content"] = "\n".join(slice_lines)
                page["start_line"] = start_line
                page["end_line"] = start_line + len(slice_lines) - 1
                page["total_lines"] = len(lines)
                page["has_more"] = page["end_line"] < len(lines)
            else:
                page["content"] = page["text"]
                page["start_line"] = 1
                page["end_line"] = len(lines)
                page["total_lines"] = len(lines)
                page["has_more"] = False
            page["kind"] = "contract_page"
            return page

        return {"ok": False, "error": "Provide one of blob_id, node_id, or page_num."}

    # ------------------------------------------------------------------
    # Contract / Document Page Index (1-indexed + TOC + FTS5)
    # ------------------------------------------------------------------

    def index_pages_json(
        self,
        path: str | Path,
        doc_id: str | None = None,
    ) -> dict[str, Any]:
        """Index a 1-indexed pages JSON file (e.g. `contract_pages.json`) into SQLite + FTS5 + TOC tree.

        Supports:
        - single-doc: a bare list of pages, or `{"pages": [...]}` sharing one doc_id;
        - multi-doc (`ingest.py` `documents_pages.json`): a `documents` array (each with `doc_id` and
          `pages`) and/or a flat `pages` list whose pages carry their own `doc_id`.
        Each document is indexed under its own doc_id, and duplicate `(doc_id, page_number)` pairs are
        de-duplicated (first occurrence wins) so indexing never fails with `UNIQUE constraint failed`.
        """
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))

        docs: list[tuple[str, str, list[dict[str, Any]], dict[str, Any]]] = []
        if isinstance(data, list):
            pages_list = [pg for pg in data if isinstance(pg, dict)]
            title = p.stem
            base_meta: dict[str, Any] = {}
        elif isinstance(data, dict):
            pages_list = [pg for pg in (data.get("pages") or []) if isinstance(pg, dict)]
            title = str(data.get("document_title") or data.get("title") or p.stem)
            base_meta = {k: v for k, v in data.items() if k not in ("pages", "documents")}
        else:
            raise ValueError(f"Unsupported pages JSON format in {path}")

        doc_entries = data.get("documents") if isinstance(data, dict) else None
        page_doc_ids = {str(pg["doc_id"]) for pg in pages_list if pg.get("doc_id") not in (None, "")}
        is_multi = (isinstance(doc_entries, list) and len(doc_entries) > 0) or len(page_doc_ids) > 1

        if not is_multi:
            single_id = doc_id or (next(iter(page_doc_ids)) if page_doc_ids else None) or p.stem
            docs.append((single_id, title, pages_list, base_meta))
        else:
            prefix = f"{doc_id}/" if doc_id else ""
            seen_doc_ids: set[str] = set()
            if isinstance(doc_entries, list):
                for i, d in enumerate(doc_entries, start=1):
                    if not isinstance(d, dict):
                        continue
                    sub_id = str(d.get("doc_id") or f"{p.stem}_{i}")
                    d_pages = d.get("pages")
                    if not isinstance(d_pages, list):
                        d_pages = [pg for pg in pages_list if str(pg.get("doc_id") or "") == sub_id]
                    d_title = str(
                        d.get("title") or d.get("document_title") or d.get("source_file") or sub_id
                    )
                    d_meta = {k: v for k, v in d.items() if k != "pages"}
                    docs.append((prefix + sub_id, d_title, [pg for pg in d_pages if isinstance(pg, dict)], d_meta))
                    seen_doc_ids.add(sub_id)
            # Flat pages whose doc_id was not covered by a `documents` entry
            grouped: dict[str, list[dict[str, Any]]] = {}
            for pg in pages_list:
                sub_id = str(pg.get("doc_id") or p.stem)
                if sub_id in seen_doc_ids:
                    continue
                grouped.setdefault(sub_id, []).append(pg)
            for sub_id, g_pages in grouped.items():
                g_title = str(g_pages[0].get("source_file") or sub_id) if g_pages else sub_id
                docs.append((prefix + sub_id, g_title, g_pages, {"doc_id": sub_id}))

        results = [
            self._index_single_doc(d_id, d_title, p, d_pages, d_meta)
            for d_id, d_title, d_pages, d_meta in docs
        ]
        self.conn.commit()
        if len(results) == 1:
            return results[0]
        return {
            "doc_id": results[0]["doc_id"] if results else None,
            "doc_ids": [r["doc_id"] for r in results],
            "doc_count": len(results),
            "title": title,
            "page_count": sum(r["page_count"] for r in results),
            "articles": sum(r["articles"] for r in results),
            "sections": sum(r["sections"] for r in results),
            "documents": results,
        }

    def index_pages_map(
        self,
        doc_id: str,
        pages_map: dict[int, str],
        *,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Index an in-memory `{page_number: text}` map into the lossless O(log N) TOC + FTS5 index."""
        pages_list = [
            {"page": int(pno), "text": str(txt or "")}
            for pno, txt in sorted(pages_map.items())
        ]
        res = self._index_single_doc(
            doc_id,
            title or doc_id,
            Path(f"{doc_id}.json"),
            pages_list,
            {"source": "in_memory"},
        )
        self.conn.commit()
        return res

    def _index_single_doc(
        self,
        resolved_doc_id: str,
        title: str,
        p: Path,
        pages: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        # Clear any existing index for this doc_id
        self.conn.execute("DELETE FROM contract_pages WHERE doc_id = ?", (resolved_doc_id,))
        self.conn.execute("DELETE FROM contract_sections WHERE doc_id = ?", (resolved_doc_id,))
        self.conn.execute("DELETE FROM contract_pages_fts WHERE doc_id = ?", (resolved_doc_id,))
        self.conn.execute("DELETE FROM contract_docs WHERE doc_id = ?", (resolved_doc_id,))

        page_rows: list[tuple[Any, ...]] = []
        fts_rows: list[tuple[Any, ...]] = []
        articles: list[dict[str, Any]] = []
        subsections: list[dict[str, Any]] = []
        seen_articles: set[str] = set()
        seen_sections: set[str] = set()
        seen_pages: set[int] = set()

        for idx, pg in enumerate(pages, start=1):
            try:
                page_num = int(pg.get("page_number") or pg.get("page") or idx)
            except (TypeError, ValueError):
                page_num = idx
            if page_num in seen_pages:
                # Duplicate (doc_id, page_number): keep the first occurrence, never crash indexing
                continue
            seen_pages.add(page_num)
            printed = pg.get("printed_page")
            printed_str = str(printed) if printed is not None else ""
            text = str(pg.get("text") or "")
            char_count = int(pg.get("char_count") or len(text))
            word_count = int(pg.get("word_count") or len(text.split()))
            page_rows.append((resolved_doc_id, page_num, printed_str, text, char_count, word_count))
            fts_rows.append((resolved_doc_id, page_num, printed_str, text))

            # Skip TOC dot-leader pages when building body article ranges
            is_toc_page = "table of contents" in text.lower() and text.count("....") >= 3
            if not is_toc_page:
                for m in _RE_ARTICLE_HEADING.finditer(text):
                    heading = " ".join(m.group(1).split()).strip()
                    art_num = m.group(2)
                    if art_num not in seen_articles:
                        seen_articles.add(art_num)
                        articles.append(
                            {
                                "section_id": f"{resolved_doc_id}:art_{art_num}",
                                "article_num": art_num,
                                "heading": heading,
                                "start_page": page_num,
                                "preview": _compact_line(text[m.start() : m.start() + 260], 200),
                            }
                        )
                for m in _RE_SECTION_HEADING.finditer(text):
                    sec_num = m.group(1)
                    sec_title = " ".join(m.group(2).split()).strip()
                    if sec_num not in seen_sections and len(sec_title) >= 3:
                        seen_sections.add(sec_num)
                        art_num = sec_num.split(".")[0]
                        subsections.append(
                            {
                                "section_id": f"{resolved_doc_id}:sec_{sec_num}",
                                "parent_id": f"{resolved_doc_id}:art_{art_num}",
                                "article_num": art_num,
                                "heading": f"{sec_num} {sec_title}",
                                "start_page": page_num,
                                "preview": _compact_line(text[m.start() : m.start() + 220], 180),
                            }
                        )

        self.conn.executemany(
            """
            INSERT INTO contract_pages (doc_id, page_number, printed_page, text, char_count, word_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            page_rows,
        )
        self.conn.executemany(
            """
            INSERT INTO contract_pages_fts (doc_id, page_number, printed_page, text)
            VALUES (?, ?, ?, ?)
            """,
            fts_rows,
        )

        # Compute article end pages and insert hierarchical sections
        total_pages = max((r[1] for r in page_rows), default=0)
        articles.sort(key=lambda a: (a["start_page"], int(a["article_num"])))
        section_rows: list[tuple[Any, ...]] = []
        valid_art_ids = {a["section_id"] for a in articles}
        for i, art in enumerate(articles):
            end_page = (
                max(art["start_page"], articles[i + 1]["start_page"] - 1)
                if i + 1 < len(articles)
                else total_pages
            )
            section_rows.append(
                (
                    art["section_id"],
                    resolved_doc_id,
                    None,
                    1,
                    art["heading"],
                    art["article_num"],
                    art["start_page"],
                    end_page,
                    art["preview"],
                )
            )

        for sec in subsections:
            parent_id = sec["parent_id"] if sec["parent_id"] in valid_art_ids else None
            section_rows.append(
                (
                    sec["section_id"],
                    resolved_doc_id,
                    parent_id,
                    2,
                    sec["heading"],
                    sec["article_num"],
                    sec["start_page"],
                    sec["start_page"],
                    sec["preview"],
                )
            )

        self.conn.executemany(
            """
            INSERT INTO contract_sections (
                section_id, doc_id, parent_id, level, heading,
                article_num, start_page, end_page, preview
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            section_rows,
        )
        self.conn.execute(
            """
            INSERT INTO contract_docs (doc_id, title, source_path, page_count, metadata_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                resolved_doc_id,
                title,
                str(p),
                len(page_rows),
                json.dumps(metadata, ensure_ascii=False, default=str),
            ),
        )
        self.conn.commit()
        return {
            "doc_id": resolved_doc_id,
            "title": title,
            "page_count": len(page_rows),
            "articles": len(articles),
            "sections": len(section_rows),
        }

    def _resolve_doc_id(self, doc_id: str | None) -> str | None:
        if doc_id:
            return doc_id
        row = self.conn.execute("SELECT doc_id FROM contract_docs LIMIT 1").fetchone()
        return str(row["doc_id"]) if row else None

    def get_contract_toc(self, doc_id: str | None = None, include_subsections: bool = False) -> list[dict[str, Any]]:
        resolved = self._resolve_doc_id(doc_id)
        if not resolved:
            return []
        if include_subsections:
            rows = self.conn.execute(
                "SELECT * FROM contract_sections WHERE doc_id = ? ORDER BY start_page ASC, level ASC",
                (resolved,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM contract_sections WHERE doc_id = ? AND level = 1 ORDER BY start_page ASC",
                (resolved,),
            ).fetchall()
        return [dict(r) for r in rows]

    def read_page(self, page_num: int, doc_id: str | None = None) -> dict[str, Any]:
        """Return exact verbatim text and citations for 1-indexed `page_num`."""
        resolved = self._resolve_doc_id(doc_id)
        if not resolved:
            return {"ok": False, "error": "No contract document indexed."}
        row = self.conn.execute(
            """
            SELECT doc_id, page_number, printed_page, text, char_count, word_count
            FROM contract_pages
            WHERE doc_id = ? AND page_number = ?
            """,
            (resolved, int(page_num)),
        ).fetchone()
        if not row:
            return {"ok": False, "error": f"Page {page_num} not found in document '{resolved}'."}
        sec_rows = self.conn.execute(
            """
            SELECT heading, level, start_page, end_page
            FROM contract_sections
            WHERE doc_id = ? AND start_page <= ? AND end_page >= ?
            ORDER BY level ASC, start_page ASC
            """,
            (resolved, int(page_num), int(page_num)),
        ).fetchall()
        return {
            "ok": True,
            "doc_id": row["doc_id"],
            "page_number": row["page_number"],
            "printed_page": row["printed_page"],
            "char_count": row["char_count"],
            "word_count": row["word_count"],
            "headings": [r["heading"] for r in sec_rows],
            "text": row["text"],
        }

    def search_contract(
        self,
        query: str,
        limit: int = 8,
        doc_id: str | None = None,
        system1: "System1Client | None" = None,
    ) -> list[dict[str, Any]]:
        """Full-text FTS5 search over indexed contract pages with optional System 1 reranking."""
        resolved = self._resolve_doc_id(doc_id)
        if not resolved or not (query or "").strip():
            return []

        fetch_limit = max(limit * 2, 12) if system1 is not None else limit
        fts_and = _sanitize_fts_query(query)
        rows = self.conn.execute(
            """
            SELECT doc_id, page_number, printed_page,
                   snippet(contract_pages_fts, 3, '[', ']', ' ... ', 28) AS snippet,
                   bm25(contract_pages_fts) AS bm25_score
            FROM contract_pages_fts
            WHERE doc_id = ? AND contract_pages_fts MATCH ?
            ORDER BY bm25_score ASC
            LIMIT ?
            """,
            (resolved, fts_and, fetch_limit),
        ).fetchall()

        if not rows:
            fts_or = _sanitize_fts_or_query(query)
            rows = self.conn.execute(
                """
                SELECT doc_id, page_number, printed_page,
                       snippet(contract_pages_fts, 3, '[', ']', ' ... ', 28) AS snippet,
                       bm25(contract_pages_fts) AS bm25_score
                FROM contract_pages_fts
                WHERE doc_id = ? AND contract_pages_fts MATCH ?
                ORDER BY bm25_score ASC
                LIMIT ?
                """,
                (resolved, fts_or, fetch_limit),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            pnum = int(r["page_number"])
            sec = self.conn.execute(
                """
                SELECT heading FROM contract_sections
                WHERE doc_id = ? AND start_page <= ? AND end_page >= ?
                ORDER BY level DESC, start_page DESC LIMIT 1
                """,
                (resolved, pnum, pnum),
            ).fetchone()
            results.append(
                {
                    "doc_id": r["doc_id"],
                    "page_number": pnum,
                    "printed_page": r["printed_page"],
                    "heading": sec["heading"] if sec else f"Page {pnum}",
                    "snippet": r["snippet"],
                    "bm25_score": round(float(r["bm25_score"]), 4),
                }
            )

        if system1 is not None and results:
            scored = system1.score_nodes(query, results)
            reranked: list[dict[str, Any]] = []
            for item, s1_prob in scored[:limit]:
                enriched = dict(item)
                enriched["s1_score"] = round(s1_prob, 4)
                reranked.append(enriched)
            return reranked

        return results[:limit]
