"""Unified 4-Arm (+ optional Arm 4) Local System-1 Harness Runner & SQLite Receipt Ledger.

Arms:
- Arm 0 (`flat_baseline`): 25 bloated decoy JSON tools + naive sliding window (no tree memory, no blobs, no System 1).
- Arm 1 (`bash_only`): 1-tool sandboxed `bash` Code Mode + naive sliding window (no blobs, no tree memory, no System 1).
- Arm 2 (`bash_tree_memory`): 1-tool sandboxed `bash` + lossless `tool_blobs` + epoch-pinned O(log N) Tree Memory + Contract Page Index (`expand`).
- Arm 3 (`full_trio`): Arm 2 + live CUDA Laya System 1 (safety gate, loop detector, bulk `s1_cli`/`s1_helper` inside bash, and tree/contract node scoring).
- Arm 4 (`hybrid_escalation`): Optional Arm 3 + escalation LLM hook when stuck or verifying final output.

Every run records an immutable, auditable SQLite receipt ledger (`receipts.db`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
import uuid
from typing import Any, Sequence

from ._util import atomic_write_text, default_external_state_dir, open_readonly_sqlite
from .checkpoints import (
    VerificationSignal,
    WorkspaceCheckpointManager,
    build_workspace_snapshot,
    parse_verification_signal,
)
from .llm_client import (
    LLMResponse,
    OpenAICompatibleClient,
    ToolCall,
    _RE_FENCED_BASH,  # noqa: F401  (re-exported for backward compatibility)
    find_bash_fences,
    parse_fallback_tool_calls,
)
from .sandbox import BashSandbox, ExecResult
from .system1 import LoopVerdict, System1Client
from .tree_memory import TreeMemory


ARM_0_FLAT_BASELINE = "flat_baseline"
ARM_1_BASH_ONLY = "bash_only"
ARM_2_BASH_TREE_MEMORY = "bash_tree_memory"
ARM_3_FULL_TRIO = "full_trio"
ARM_4_HYBRID_ESCALATION = "hybrid_escalation"

VALID_ARMS = (
    ARM_0_FLAT_BASELINE,
    ARM_1_BASH_ONLY,
    ARM_2_BASH_TREE_MEMORY,
    ARM_3_FULL_TRIO,
    ARM_4_HYBRID_ESCALATION,
)

COMPLETION_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
MAX_CONSECUTIVE_FORMAT_ERRORS = 4
MAX_SUBMIT_CRITIC_REJECTIONS = 2
FORMAT_ERROR_REPROMPT = (
    "Format error: no ```bash command block found. "
    "Put your shell command inside a single ```bash ... ``` block (do not just show code in prose). "
    f"When the task is completely done and verified, run `echo {COMPLETION_SENTINEL}`."
)
SUBMIT_CRITIC_NUDGE = (
    "Verification check: recent output shows unresolved errors or unverified edits. "
    "Inspect the failure, fix it, and re-verify before submitting."
)

# The sentinel only counts when the agent explicitly EMITS it (echo/printf) and it appears as a
# standalone stdout line: `cat`/`grep` of a file that merely mentions it must never end the run.
_RE_SENTINEL_EMIT_CMD = re.compile(
    r"\b(?:echo|printf)\b[^\n;&|]*\b" + re.escape(COMPLETION_SENTINEL) + r"\b"
)


def _stdout_has_sentinel_line(stdout: str) -> bool:
    return any(ln.strip() == COMPLETION_SENTINEL for ln in (stdout or "").splitlines())


def _command_emits_sentinel(command: str) -> bool:
    return bool(_RE_SENTINEL_EMIT_CMD.search(command or ""))


def _prose_has_sentinel_line(content: str) -> bool:
    """True only when the sentinel stands alone on a line (not embedded in a sentence)."""
    for ln in (content or "").splitlines():
        if ln.strip().strip("`*_\"'").strip() == COMPLETION_SENTINEL:
            return True
    return False


def _safe_path_component(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "")).strip("._") or "run"


def _reject_inside_workspace(label: str, path: Path, workspace: Path) -> None:
    if path.is_relative_to(workspace):
        raise ValueError(
            f"{label}={path} is inside workspace_dir={workspace}. Harness state (memory, checkpoints, "
            "receipts) must live OUTSIDE the agent-writable workspace; choose a sibling directory or "
            "leave it unset to use the external XDG state directory."
        )


def _aggregate_llm_stats(clients: Sequence[OpenAICompatibleClient | None]) -> dict[str, Any]:
    """Aggregate LLMStats across the primary and (optional) escalation clients."""
    uniq: list[OpenAICompatibleClient] = []
    seen: set[int] = set()
    for c in clients:
        if c is not None and id(c) not in seen:
            seen.add(id(c))
            uniq.append(c)
    ratios: list[float] = []
    agg: dict[str, Any] = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_prompt_tokens": 0,
        "peak_context_tokens": 0,
        "peak_prompt_chars": 0,
        "total_latency_ms": 0.0,
    }
    for c in uniq:
        st = c.stats
        agg["calls"] += st.calls
        agg["prompt_tokens"] += st.prompt_tokens
        agg["completion_tokens"] += st.completion_tokens
        agg["cached_prompt_tokens"] += st.cached_prompt_tokens
        agg["peak_context_tokens"] = max(agg["peak_context_tokens"], st.peak_context_tokens)
        agg["peak_prompt_chars"] = max(agg["peak_prompt_chars"], st.peak_prompt_chars)
        agg["total_latency_ms"] += st.total_latency_ms
        ratios.extend(st.prefix_match_ratios)
    agg["mean_prefix_match_ratio"] = round(sum(ratios) / len(ratios), 4) if ratios else 0.0
    agg["total_latency_ms"] = round(agg["total_latency_ms"], 2)
    return agg


# ---------------------------------------------------------------------------
# Tool schemas for Arm 0 (25 bloated decoy tools) vs Arms 1-4 (minimal 1-tool Code Mode)
# ---------------------------------------------------------------------------


def _tool_spec(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
            },
        },
    }


BASH_TOOL_SCHEMA: dict[str, Any] = _tool_spec(
    "bash",
    (
        "Execute a shell command inside the sandboxed workspace (supports python3, sqlite3, "
        "awk, rg/grep, jq, etc.). Large outputs are automatically stored losslessly in tool_blobs."
    ),
    {"command": {"type": "string", "description": "Shell command to execute inside workspace."}},
    required=["command"],
)

EXPAND_TOOL_SCHEMA: dict[str, Any] = _tool_spec(
    "expand",
    (
        "Lossless retrieval from Tree Memory, tool_blobs, or the indexed 1-indexed Contract PDF. "
        "Provide one of: blob_id (plus optional start_line/max_lines), node_id, page_num, "
        "or contract_query (FTS5 + System 1 search over contract pages), or toc=true."
    ),
    {
        "blob_id": {"type": "string", "description": "Exact blob_id from a truncated tool output."},
        "node_id": {"type": "string", "description": "Tree memory node_id to expand into child turns/facts."},
        "page_num": {"type": "integer", "description": "1-indexed contract page number to read verbatim."},
        "contract_query": {"type": "string", "description": "Search query across indexed contract pages."},
        "toc": {"type": "boolean", "description": "If true, return the contract Table of Contents articles."},
        "start_line": {"type": "integer", "description": "1-indexed start line for blob/page slicing."},
        "max_lines": {"type": "integer", "description": "Maximum lines to return (default 80)."},
    },
    required=[],
)


def build_arm0_bloated_tools() -> list[dict[str, Any]]:
    """25 verbose decoy + narrow JSON tools reproducing typical bloated MCP/agent toolbars."""
    defs: list[tuple[str, str, dict[str, Any], list[str]]] = [
        (
            "list_workspace_files",
            "List files and directories inside the workspace folder with file sizes and extensions.",
            {"subdir": {"type": "string", "description": "Optional relative subdirectory path."}},
            [],
        ),
        (
            "read_file_lines",
            "Read a line slice from a plain text or CSV file in the workspace.",
            {
                "path": {"type": "string", "description": "Relative path inside workspace."},
                "start_line": {"type": "integer", "description": "1-indexed start line."},
                "max_lines": {"type": "integer", "description": "Maximum lines to read (up to 100)."},
            },
            ["path"],
        ),
        (
            "run_sqlite_query",
            "Execute a read-only SQL SELECT query against a SQLite database file in the workspace.",
            {
                "db_path": {"type": "string", "description": "Relative path to .sqlite file."},
                "sql": {"type": "string", "description": "Read-only SQL SELECT statement."},
                "limit": {"type": "integer", "description": "Row cap (default 50)."},
            },
            ["db_path", "sql"],
        ),
        (
            "search_text_files",
            "Search for a substring across text or JSON files in the workspace.",
            {
                "pattern": {"type": "string", "description": "Case-insensitive text pattern."},
                "path": {"type": "string", "description": "Optional relative file path."},
            },
            ["pattern"],
        ),
        (
            "get_sqlite_schema",
            "Inspect table names and columns of a SQLite database in the workspace.",
            {"db_path": {"type": "string", "description": "Relative path to .sqlite file."}},
            ["db_path"],
        ),
        (
            "filter_txdot_line_items",
            "Filter TxDOT highway bid tabulation rows by county, vendor_name, bid_code, or minimum unit price.",
            {
                "vendor_name": {"type": "string"},
                "county": {"type": "string"},
                "bid_code": {"type": "string"},
                "min_unit_price": {"type": "number"},
                "limit": {"type": "integer"},
            },
            [],
        ),
        (
            "filter_chicago_revisions",
            "Filter City of Chicago construction contracts and revisions by department, vendor, or award_amount.",
            {
                "department": {"type": "string"},
                "vendor_name": {"type": "string"},
                "min_award": {"type": "number"},
                "limit": {"type": "integer"},
            },
            [],
        ),
        (
            "filter_nyc_sca_change_orders",
            "Filter NYC School Construction Authority change orders by borough, status, or document_type.",
            {
                "boro": {"type": "string"},
                "document_type": {"type": "string"},
                "status": {"type": "string"},
                "limit": {"type": "integer"},
            },
            [],
        ),
        (
            "filter_nyc_hpd_omo",
            "Filter NYC HPD Open Market Order emergency repair charges by borough, worktype, or award amount.",
            {
                "boro": {"type": "string"},
                "worktype": {"type": "string"},
                "min_amount": {"type": "number"},
                "limit": {"type": "integer"},
            },
            [],
        ),
        (
            "lookup_vendor_profile",
            "Retrieve aggregated award totals, revision counts, and addresses for a named contractor vendor.",
            {"vendor_name": {"type": "string"}, "include_revisions": {"type": "boolean"}},
            ["vendor_name"],
        ),
        (
            "detect_duplicate_invoices",
            "Scan invoice or bid tables for potential exact or near-duplicate billing amounts on the same date.",
            {"table": {"type": "string"}, "tolerance_dollars": {"type": "number"}},
            ["table"],
        ),
        (
            "check_split_purchase_orders",
            "Identify clusters of purchase orders or change orders structured just below an approval threshold.",
            {"table": {"type": "string"}, "threshold_amount": {"type": "number"}, "window_days": {"type": "integer"}},
            ["table", "threshold_amount"],
        ),
        (
            "compute_markup_percentage",
            "Calculate overhead and profit markup percentage given base cost and billed total.",
            {"base_cost": {"type": "number"}, "billed_total": {"type": "number"}},
            ["base_cost", "billed_total"],
        ),
        (
            "check_retainage_compliance",
            "Verify whether withheld retainage matches contract percentage thresholds across payment applications.",
            {"earned_total": {"type": "number"}, "withheld_amount": {"type": "number"}, "rate_pct": {"type": "number"}},
            ["earned_total", "withheld_amount"],
        ),
        (
            "check_notice_deadline_days",
            "Compute calendar days elapsed between an event date and written notice submission date.",
            {"event_date": {"type": "string"}, "notice_date": {"type": "string"}, "allowed_days": {"type": "integer"}},
            ["event_date", "notice_date"],
        ),
        (
            "summarize_contract_article",
            "Retrieve a high-level summary of a named article from the Uniform General Conditions contract.",
            {"article_number": {"type": "integer"}, "include_subclauses": {"type": "boolean"}},
            ["article_number"],
        ),
        (
            "read_contract_page_json",
            "Read a specific 1-indexed page from data/raw/contract_pages.json.",
            {"page_number": {"type": "integer"}, "json_path": {"type": "string"}},
            ["page_number"],
        ),
        (
            "search_contract_keywords",
            "Find pages in contract_pages.json mentioning a specific legal keyword or clause phrase.",
            {"keyword": {"type": "string"}, "max_hits": {"type": "integer"}},
            ["keyword"],
        ),
        (
            "extract_gmp_contingency_rules",
            "Extract provisions governing Guaranteed Maximum Price (GMP) contingency and buyout savings.",
            {"section_hint": {"type": "string"}},
            [],
        ),
        (
            "validate_schedule_of_values",
            "Check whether a Schedule of Values separates overhead/profit markups from direct Cost of the Work.",
            {"line_items_json": {"type": "string"}},
            ["line_items_json"],
        ),
        (
            "flag_unbalanced_bid_items",
            "Compare contractor bid unit prices against engineer estimate unit prices for outlier ratios.",
            {"ratio_threshold": {"type": "number"}, "limit": {"type": "integer"}},
            [],
        ),
        (
            "compute_change_order_rollup",
            "Aggregate change order counts and dollar values grouped by contract identifier.",
            {"contract_id": {"type": "string"}, "group_by": {"type": "string"}},
            [],
        ),
        (
            "verify_audit_rights_clause",
            "Check State Auditor's Office (SAO) and Owner administrative inspection rights in the contract.",
            {"jurisdiction": {"type": "string"}},
            [],
        ),
        (
            "write_findings",
            "Write or update audit findings to findings.json inside the workspace.",
            {
                "findings_json": {
                    "type": "string",
                    "description": "JSON string or list of audit finding objects (each with record_table, record_id, trap_type, overcharge_usd, cited_pdf_pages, explanation).",
                },
                "append": {"type": "boolean", "description": "If true, append to existing findings.json instead of overwriting."},
            },
            ["findings_json"],
        ),
        (
            "submit_audit_report",
            "Finalize and emit the completed construction audit report, saving findings_json to findings.json if provided.",
            {"summary": {"type": "string"}, "findings_json": {"type": "string"}},
            ["summary"],
        ),
    ]
    return [_tool_spec(n, d, p, r) for n, d, p, r in defs]


# ---------------------------------------------------------------------------
# SQLite Auditable Receipt Ledger (`receipts.db`)
# ---------------------------------------------------------------------------


class ReceiptLedger:
    """Immutable SQLite ledger recording every run, turn, tool call, System 1 score, and KV metric."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                arm TEXT NOT NULL,
                model TEXT NOT NULL,
                task_id TEXT NOT NULL,
                started_at REAL NOT NULL,
                finished_at REAL,
                status TEXT NOT NULL,
                final_answer TEXT,
                total_turns INTEGER NOT NULL DEFAULT 0,
                total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_cached_tokens INTEGER NOT NULL DEFAULT 0,
                mean_prefix_hit_ratio REAL NOT NULL DEFAULT 0.0,
                peak_context_tokens INTEGER NOT NULL DEFAULT 0,
                total_s1_calls INTEGER NOT NULL DEFAULT 0,
                total_s1_items INTEGER NOT NULL DEFAULT 0,
                total_blocked_cmds INTEGER NOT NULL DEFAULT 0,
                total_loop_nudges INTEGER NOT NULL DEFAULT 0,
                elapsed_ms REAL NOT NULL DEFAULT 0.0,
                config_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS receipts (
                receipt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                turn INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                tool_name TEXT,
                command_or_args TEXT,
                allowed INTEGER,
                s1_risk_prob REAL,
                s1_loop_prob REAL,
                s1_details_json TEXT,
                exit_code INTEGER,
                blob_id TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                cached_tokens INTEGER,
                prefix_hit_ratio REAL,
                peak_context_tokens INTEGER,
                elapsed_ms REAL,
                output_preview TEXT,
                created_at REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_receipts_run_turn ON receipts(run_id, turn);
            """
        )
        self.conn.commit()

    def start_run(
        self,
        run_id: str,
        arm: str,
        model: str,
        task_id: str,
        config: dict[str, Any],
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO runs (run_id, arm, model, task_id, started_at, status, config_json)
            VALUES (?, ?, ?, ?, ?, 'running', ?)
            """,
            (run_id, arm, model, task_id, time.time(), json.dumps(config, ensure_ascii=False)),
        )
        self.conn.commit()

    def log_event(
        self,
        run_id: str,
        turn: int,
        event_type: str,
        tool_name: str | None = None,
        command_or_args: str | None = None,
        allowed: bool | None = None,
        s1_risk_prob: float | None = None,
        s1_loop_prob: float | None = None,
        s1_details: dict[str, Any] | None = None,
        exit_code: int | None = None,
        blob_id: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cached_tokens: int | None = None,
        prefix_hit_ratio: float | None = None,
        peak_context_tokens: int | None = None,
        elapsed_ms: float | None = None,
        output_preview: str | None = None,
    ) -> int:
        cur = self.conn.execute(
            """
            INSERT INTO receipts (
                run_id, turn, event_type, tool_name, command_or_args, allowed,
                s1_risk_prob, s1_loop_prob, s1_details_json, exit_code, blob_id,
                prompt_tokens, completion_tokens, cached_tokens, prefix_hit_ratio,
                peak_context_tokens, elapsed_ms, output_preview, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                turn,
                event_type,
                tool_name,
                command_or_args,
                None if allowed is None else (1 if allowed else 0),
                s1_risk_prob,
                s1_loop_prob,
                json.dumps(s1_details, ensure_ascii=False) if s1_details is not None else None,
                exit_code,
                blob_id,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                prefix_hit_ratio,
                peak_context_tokens,
                elapsed_ms,
                (output_preview or "")[:600] if output_preview is not None else None,
                time.time(),
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def finish_run(
        self,
        run_id: str,
        status: str,
        final_answer: str,
        total_turns: int,
        total_prompt_tokens: int,
        total_completion_tokens: int,
        total_cached_tokens: int,
        mean_prefix_hit_ratio: float,
        peak_context_tokens: int,
        total_s1_calls: int,
        total_s1_items: int,
        total_blocked_cmds: int,
        total_loop_nudges: int,
        elapsed_ms: float,
    ) -> None:
        self.conn.execute(
            """
            UPDATE runs
            SET finished_at = ?, status = ?, final_answer = ?, total_turns = ?,
                total_prompt_tokens = ?, total_completion_tokens = ?, total_cached_tokens = ?,
                mean_prefix_hit_ratio = ?, peak_context_tokens = ?, total_s1_calls = ?,
                total_s1_items = ?, total_blocked_cmds = ?, total_loop_nudges = ?, elapsed_ms = ?
            WHERE run_id = ?
            """,
            (
                time.time(),
                status,
                final_answer,
                total_turns,
                total_prompt_tokens,
                total_completion_tokens,
                total_cached_tokens,
                round(mean_prefix_hit_ratio, 4),
                peak_context_tokens,
                total_s1_calls,
                total_s1_items,
                total_blocked_cmds,
                total_loop_nudges,
                round(elapsed_ms, 2),
                run_id,
            ),
        )
        self.conn.commit()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def get_receipts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM receipts WHERE run_id = ? ORDER BY receipt_id ASC", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Configuration & Run Result
# ---------------------------------------------------------------------------


@dataclass
class HarnessConfig:
    arm: str = ARM_3_FULL_TRIO
    workspace_dir: str | Path = "."
    workspace_rw: bool = False
    # None -> external XDG state dir (`~/.local/state/proofledger`). Must be OUTSIDE workspace_dir.
    # Per-run memory.sqlite / checkpoints / scratch live under `state_dir / <run_id>`.
    state_dir: str | Path | None = None
    receipts_db_path: str | Path | None = None
    memory_db_path: str | Path | None = None
    contract_pages_json: str | Path | None = None
    max_turns: int = 16
    sliding_window_turns: int = 6
    branch_factor: int = 4
    tree_activate_tokens: int = 10_000
    max_inline_chars: int = 8000
    command_timeout_s: float = 30.0
    use_bwrap: bool = True
    # Fail closed by default: never silently run agent commands on the host when bwrap is missing.
    allow_unsandboxed_fallback: bool = False
    # `--unshare-net` stays ON unless explicitly opted out. Prefer `s1_unix_socket` for local S1.
    allow_host_network: bool = False
    s1_unix_socket: str | Path | None = None
    # None -> backend default (LayaBackend uses LAYA_BASE_URL / loopback; cloud backends their own).
    s1_url: str | None = None
    s1_backend: str = "laya"
    safety_threshold: float = 0.72
    loop_threshold: float = 0.78
    semantic_loop_detection: bool = False
    strict_single_bash_block: bool = True
    pure_single_tool: bool = True
    text_based_bash: bool = True
    enable_workspace_snapshot: bool = True
    enable_checkpointing: bool = True
    enable_submit_critic: bool = True
    submit_critic_threshold: float = 0.72
    enable_branch_pivot: bool = True
    enable_s1_prompt_hint: bool = False
    system_prompt_extra: str = ""

    def __post_init__(self) -> None:
        if self.arm not in VALID_ARMS:
            raise ValueError(f"Invalid arm {self.arm!r}. Must be one of {VALID_ARMS}")


@dataclass
class RunResult:
    run_id: str
    arm: str
    task_id: str
    status: str
    final_answer: str
    turns: int
    llm_stats: dict[str, Any]
    system1_stats: dict[str, Any]
    memory_stats: dict[str, Any]
    blocked_commands: int
    loop_nudges: int
    escalations: int
    elapsed_ms: float
    receipts_db_path: str
    checkpoint_restores: int = 0
    submit_critic_rejections: int = 0
    branch_pivots: int = 0


# ---------------------------------------------------------------------------
# System Prompts per Arm
# ---------------------------------------------------------------------------


def _build_system_prompt(config: HarnessConfig, has_contract_index: bool) -> str:
    if config.arm == ARM_0_FLAT_BASELINE:
        prompt = (
            "You are a precise, evidence-driven analytical agent working inside a local workspace.\n"
            "Always verify facts, exact figures, and citations directly from data before answering.\n"
            "You have 25 specialized JSON tools available. Choose the appropriate tool(s) "
            "to inspect files, query SQLite tables, or check contract clauses.\n"
            "When you have completed the task, respond directly with your final answer (no tool calls)."
        )
    elif config.arm == ARM_1_BASH_ONLY or config.pure_single_tool:
        # Invisible-harness minimal prompt: identical crisp prompt as `bash_only` across
        # bash_only, bash_tree_memory, full_trio, and hybrid_escalation in pure_single_tool mode.
        if config.text_based_bash:
            prompt = (
                "You are a precise, evidence-driven analytical agent working inside a local workspace.\n"
                "Always verify facts, exact figures, and counts directly from data before answering. "
                "Never fabricate numbers or citations.\n"
                "Respond using this exact structure on every turn:\n"
                "THOUGHT: <brief 1-2 sentence plan>\n"
                "```bash\n"
                "<single shell command>\n"
                "```\n"
                "Output EXACTLY ONE ```bash block per turn and wait for real execution output. "
                "Never simulate output or paste code without writing it to disk. "
                f"When completely done and verified, run `echo {COMPLETION_SENTINEL}`."
            )
        else:
            prompt = (
                "You are a precise, evidence-driven analytical agent working inside a local workspace.\n"
                "Always verify facts, exact figures, and counts directly from data before answering. "
                "Never fabricate numbers or citations.\n"
                "When you have completed the task, respond directly with your final answer (no tool calls).\n"
                "You have ONE tool: `bash`. Write short, self-contained shell/Python/sqlite3 commands "
                "to inspect files, edit code/data when needed, and compute exact answers."
            )
        if has_contract_index and config.arm in (
            ARM_2_BASH_TREE_MEMORY,
            ARM_3_FULL_TRIO,
            ARM_4_HYBRID_ESCALATION,
        ):
            s1_flag = (
                " --s1-rerank"
                if config.arm in (ARM_3_FULL_TRIO, ARM_4_HYBRID_ESCALATION)
                else ""
            )
            prompt += (
                "\nAn indexed 1-indexed contract PDF is available inside `bash` via:\n"
                "  python3 -m harness.memory_cli toc\n"
                f"  python3 -m harness.memory_cli search-contract --query \"...\"{s1_flag}\n"
                "  python3 -m harness.memory_cli read-page --page <N>"
            )
        if config.enable_s1_prompt_hint and config.arm in (
            ARM_3_FULL_TRIO,
            ARM_4_HYBRID_ESCALATION,
        ):
            prompt += (
                "\nFor bulk semantic scoring across many rows in SQLite, call local CUDA System 1 inside `bash`:\n"
                "  python3 -m harness.s1_cli noul --statement \"...\" --db <db> --table <t> --id-col rowid --text-col <col> --out-col s1_prob\n"
                "or in Python: `import s1_helper; probs = s1_helper.noul(items, statement)`."
            )
    else:
        # Legacy 2-tool mode (pure_single_tool=False): bash + expand
        prompt = (
            "You are a precise, evidence-driven agent working inside a local workspace.\n"
            "You have `bash` and `expand` (for lossless retrieval of offloaded `blob_id` outputs or history `node_id`s).\n"
            "Verify exact results directly before answering; when finished, respond directly without tool calls."
        )
        if has_contract_index:
            prompt += (
                "\nAn indexed 1-indexed contract PDF is available via `expand(toc=true)`, "
                "`expand(contract_query=\"...\")`, and `expand(page_num=N)`."
            )
        if config.enable_s1_prompt_hint and config.arm in (
            ARM_3_FULL_TRIO,
            ARM_4_HYBRID_ESCALATION,
        ):
            prompt += (
                "\nFor bulk semantic scoring across many rows in SQLite, call local CUDA System 1 inside `bash`:\n"
                "  python3 -m harness.s1_cli noul --statement \"...\" --db <db> --table <t> --id-col rowid --text-col <col> --out-col s1_prob\n"
                "or in Python: `import s1_helper; probs = s1_helper.noul(items, statement)`."
            )
    if config.system_prompt_extra:
        prompt += "\n" + config.system_prompt_extra
    return prompt


# ---------------------------------------------------------------------------
# Unified HarnessAgent
# ---------------------------------------------------------------------------


class HarnessAgent:
    """Unified 4-arm (+ optional Arm 4) agent runner."""

    def __init__(
        self,
        config: HarnessConfig,
        llm_client: OpenAICompatibleClient,
        system1: System1Client | None = None,
        escalation_client: OpenAICompatibleClient | None = None,
    ) -> None:
        self.config = config
        self.llm = llm_client
        self.escalation_client = escalation_client
        self.workspace_dir = Path(config.workspace_dir).expanduser().resolve()

        # Harness state MUST live outside the agent-writable workspace (S-H2): otherwise a workspace_rw
        # agent could tamper with memory.sqlite, checkpoint snapshots, or the receipts ledger.
        raw_state = config.state_dir if config.state_dir is not None else default_external_state_dir()
        self.state_dir = Path(raw_state).expanduser().resolve()
        _reject_inside_workspace("state_dir", self.state_dir, self.workspace_dir)
        for label, raw in (
            ("receipts_db_path", config.receipts_db_path),
            ("memory_db_path", config.memory_db_path),
        ):
            if raw is not None and str(raw) != ":memory:":
                _reject_inside_workspace(label, Path(raw).expanduser().resolve(), self.workspace_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.receipts_db_path = (
            Path(config.receipts_db_path).resolve()
            if config.receipts_db_path
            else (self.state_dir / "receipts.db")
        )
        self.ledger = ReceiptLedger(self.receipts_db_path)

        # System 1 enabled in Arm 3 & Arm 4. `base_url` is only forwarded when explicitly configured
        # so cloud backends (e.g. gemini_decision_2) never receive a loopback Laya URL (B-C1).
        self.s1_enabled = config.arm in (ARM_3_FULL_TRIO, ARM_4_HYBRID_ESCALATION)
        if self.s1_enabled:
            self.system1 = system1 or System1Client(
                backend=config.s1_backend,
                base_url=config.s1_url or None,
                fail_open_on_error=False,
            )
        else:
            self.system1 = None

        # Tree Memory + lossless blobs enabled in Arm 2, Arm 3, Arm 4
        self.tree_memory_enabled = config.arm in (
            ARM_2_BASH_TREE_MEMORY,
            ARM_3_FULL_TRIO,
            ARM_4_HYBRID_ESCALATION,
        )

        # Per-run resources (memory.sqlite, checkpoints, scratch, sandbox) are isolated under
        # `state_dir / <run_id>` so a second run never inherits Run-1 memory (B-H7).
        self.memory: TreeMemory | None = None  # type: ignore[assignment]
        self.sandbox: BashSandbox | None = None  # type: ignore[assignment]
        self.run_state_dir: Path | None = None
        self.scratch_dir: Path | None = None
        self.has_contract_index = False
        self._run_key: str | None = None
        self._run_resources_used = False
        self._prepare_run_resources(self._new_run_id())

    def _new_run_id(self) -> str:
        return f"{self.config.arm}_{uuid.uuid4().hex[:10]}"

    def _sandbox_s1_url(self) -> str | None:
        if self.config.s1_url:
            return self.config.s1_url
        if str(self.config.s1_backend).strip().lower() == "laya":
            return os.environ.get("LAYA_BASE_URL") or os.environ.get("HARNESS_S1_URL") or None
        return None

    def _prepare_run_resources(self, run_id: str) -> None:
        """Create isolated per-run memory, checkpoint/scratch dirs, and sandbox under state_dir/run_id."""
        config = self.config
        prev_dir = self.run_state_dir
        prev_unused = self.memory is not None and not self._run_resources_used
        if self.memory is not None:
            self.memory.close()

        base = _safe_path_component(run_id)
        run_dir = self.state_dir / base
        suffix = 1
        while run_dir.exists():
            # Never reuse (and never silently delete) an existing run directory
            run_dir = self.state_dir / f"{base}_{suffix}"
            suffix += 1
        run_dir.mkdir(parents=True, exist_ok=False)

        if prev_unused and prev_dir is not None and prev_dir != run_dir and prev_dir.is_relative_to(self.state_dir):
            shutil.rmtree(prev_dir, ignore_errors=True)

        self.run_state_dir = run_dir
        self.scratch_dir = run_dir / "scratch"
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

        memory_path: str | Path = (
            config.memory_db_path if config.memory_db_path is not None else (run_dir / "memory.sqlite")
        )
        self.memory = TreeMemory(
            db_path=memory_path,
            branch_factor=config.branch_factor,
            tree_activate_tokens=config.tree_activate_tokens,
        )

        self.has_contract_index = False
        if config.contract_pages_json and Path(config.contract_pages_json).exists():
            if self.tree_memory_enabled:
                self.memory.index_pages_json(config.contract_pages_json)
                self.has_contract_index = True

        # Sandbox for Arms 1-4 (and helper for safe path checks)
        self.sandbox = BashSandbox(
            workspace_dir=config.workspace_dir,
            workspace_rw=config.workspace_rw,
            scratch_dir=self.scratch_dir,
            timeout_s=config.command_timeout_s,
            max_inline_chars=config.max_inline_chars,
            use_bwrap=config.use_bwrap,
            allow_loopback_s1=self.s1_enabled,
            s1_url=self._sandbox_s1_url(),
            system1=self.system1,
            memory=self.memory if self.tree_memory_enabled else None,
            offload_blobs=self.tree_memory_enabled,
            safety_threshold=config.safety_threshold,
            single_tool_memory_cli=bool(self.tree_memory_enabled and config.pure_single_tool),
            contract_pages_json=config.contract_pages_json,
            allow_unsandboxed_fallback=config.allow_unsandboxed_fallback,
            allow_host_network=config.allow_host_network,
            s1_unix_socket=config.s1_unix_socket,
        )
        self._run_key = run_id
        self._run_resources_used = False

    def close(self) -> None:
        if self.memory is not None:
            self.memory.close()
        self.ledger.close()

    def _is_text_based_bash(self) -> bool:
        return bool(
            self.config.text_based_bash
            and self.config.arm != ARM_0_FLAT_BASELINE
            and (self.config.arm == ARM_1_BASH_ONLY or self.config.pure_single_tool)
        )

    def _tools_for_arm(self) -> list[dict[str, Any]]:
        if self.config.arm == ARM_0_FLAT_BASELINE:
            return build_arm0_bloated_tools()
        if self.config.arm == ARM_1_BASH_ONLY:
            return [BASH_TOOL_SCHEMA]
        if self.config.pure_single_tool:
            return [BASH_TOOL_SCHEMA]
        return [BASH_TOOL_SCHEMA, EXPAND_TOOL_SCHEMA]

    # ------------------------------------------------------------------
    # Arm 0 Narrow Tool Execution (for fair baseline benchmarking)
    # ------------------------------------------------------------------

    def _resolve_workspace_path(self, rel_path: str) -> Path:
        ws = Path(self.config.workspace_dir).resolve()
        target = (ws / rel_path).resolve()
        # Component-wise containment: `startswith` would accept a sibling like `/ws_evil` for `/ws`.
        if not target.is_relative_to(ws):
            raise PermissionError(f"Path escapes workspace: {rel_path}")
        return target

    def _arm0_contract_json_path(self, raw_path: Any = None) -> Path | None:
        ws = Path(self.config.workspace_dir).resolve()
        configured = (
            Path(self.config.contract_pages_json).resolve()
            if self.config.contract_pages_json and Path(self.config.contract_pages_json).exists()
            else None
        )
        if raw_path:
            p = Path(str(raw_path))
            cand = self._resolve_workspace_path(str(raw_path)) if not p.is_absolute() else p.resolve()
            # Confine agent-supplied json_path to the workspace (or the operator-configured file)
            if not (cand.is_relative_to(ws) or (configured is not None and cand == configured)):
                raise PermissionError(f"json_path escapes workspace: {raw_path}")
            if cand.is_file():
                return cand
        if configured is not None:
            return configured
        ws_default = ws / "contract_pages.json"
        if ws_default.is_file() and ws_default.resolve().is_relative_to(ws):
            return ws_default
        return None

    def _arm0_save_findings(self, raw_findings: Any, append: bool = False) -> tuple[Path, int]:
        ws = Path(self.config.workspace_dir).resolve()
        out_path = (ws / "findings.json") if self.config.workspace_rw else (self.scratch_dir / "findings.json")

        items: list[dict[str, Any]] = []
        if isinstance(raw_findings, str):
            parsed = json.loads(raw_findings)
        else:
            parsed = raw_findings

        if isinstance(parsed, list):
            items = [x for x in parsed if isinstance(x, dict)]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("findings"), list):
                items = [x for x in parsed["findings"] if isinstance(x, dict)]
            elif "record_id" in parsed or "trap_type" in parsed:
                items = [parsed]

        if append and out_path.exists():
            try:
                existing = json.loads(out_path.read_text(encoding="utf-8"))
                prev = existing.get("findings", []) if isinstance(existing, dict) else (existing if isinstance(existing, list) else [])
                if isinstance(prev, list):
                    items = [x for x in prev if isinstance(x, dict)] + items
            except Exception:
                pass

        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Atomic, symlink-refusing write (a planted `findings.json -> /etc/...` symlink is rejected)
        atomic_write_text(out_path, json.dumps({"findings": items}, indent=2, ensure_ascii=False))
        return out_path, len(items)

    def _execute_arm0_tool(self, call: ToolCall) -> tuple[str, int]:
        name = call.name
        args = call.arguments
        ws = Path(self.config.workspace_dir).resolve()
        # Normalize common short aliases in case a small model uses them
        alias_map = {
            "query_sql": "run_sqlite_query",
            "read_contract_page": "read_contract_page_json",
            "search_contract_text": "search_contract_keywords",
        }
        name = alias_map.get(name, name)
        try:
            if name == "list_workspace_files":
                sub = str(args.get("subdir") or "")
                target = self._resolve_workspace_path(sub) if sub else ws
                entries = []
                for p in sorted(target.iterdir())[:100]:
                    entries.append(f"{p.name}{'/' if p.is_dir() else ''} ({p.stat().st_size} bytes)")
                return "\n".join(entries) or "(empty directory)", 0

            if name == "read_file_lines":
                target = self._resolve_workspace_path(str(args.get("path") or ""))
                start = max(1, int(args.get("start_line") or 1))
                max_l = max(1, min(100, int(args.get("max_lines") or 50)))
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[start - 1 : start - 1 + max_l]), 0

            if name == "search_text_files":
                pattern = str(args.get("pattern") or "").lower()
                if not pattern:
                    return "Error: pattern is required.", 1
                rel_p = str(args.get("path") or "")
                files = [self._resolve_workspace_path(rel_p)] if rel_p else [
                    p for p in sorted(ws.iterdir()) if p.is_file() and p.suffix.lower() in (".md", ".txt", ".json", ".csv")
                ]
                hits: list[dict[str, Any]] = []
                for fpath in files:
                    try:
                        for lineno, line in enumerate(fpath.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
                            if pattern in line.lower():
                                hits.append({"file": fpath.name, "line": lineno, "text": line[:200]})
                                if len(hits) >= 20:
                                    break
                    except Exception:
                        continue
                    if len(hits) >= 20:
                        break
                return json.dumps(hits, ensure_ascii=False, indent=2), 0

            if name == "get_sqlite_schema":
                db_arg = str(args.get("db_path") or "")
                if not db_arg and (ws / "audit_ledger.sqlite").exists():
                    db_arg = "audit_ledger.sqlite"
                target = self._resolve_workspace_path(db_arg)
                conn = open_readonly_sqlite(target)
                try:
                    rows = conn.execute(
                        "SELECT name, sql FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                    return json.dumps([{"table": r[0], "sql": r[1]} for r in rows], indent=2), 0
                finally:
                    conn.close()

            if name == "run_sqlite_query":
                db_arg = str(args.get("db_path") or "")
                if not db_arg and (ws / "audit_ledger.sqlite").exists():
                    db_arg = "audit_ledger.sqlite"
                target = self._resolve_workspace_path(db_arg)
                sql = str(args.get("sql") or "").strip()
                first_word = sql.split(None, 1)[0].lower() if sql else ""
                if first_word not in ("select", "with", "pragma"):
                    return "Error: only read-only SELECT/WITH/PRAGMA queries are allowed.", 1
                limit = max(1, min(200, int(args.get("limit") or 50)))
                conn = open_readonly_sqlite(target)
                try:
                    cur = conn.execute(sql)
                    cols = [d[0] for d in (cur.description or [])]
                    rows = [dict(zip(cols, r)) for r in cur.fetchmany(limit)]
                    out = json.dumps(rows, ensure_ascii=False, indent=2)
                    if len(out) > self.config.max_inline_chars:
                        out = out[: self.config.max_inline_chars] + "\n... [TRUNCATED]"
                    return out, 0
                finally:
                    conn.close()

            if name == "read_contract_page_json":
                pnum = int(args.get("page_number") or args.get("page") or 1)
                jpath = self._arm0_contract_json_path(args.get("json_path"))
                if not jpath:
                    return "Error: contract_pages.json not found.", 1
                data = json.loads(jpath.read_text(encoding="utf-8"))
                pages_list = data.get("pages", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                for pg in pages_list:
                    if isinstance(pg, dict) and int(pg.get("page_number", 0) or 0) == pnum:
                        return str(pg.get("text", ""))[: self.config.max_inline_chars], 0
                return f"Page {pnum} not found.", 1

            if name == "search_contract_keywords":
                kw = str(args.get("keyword") or args.get("query") or "").lower()
                max_hits = max(1, min(10, int(args.get("max_hits") or 5)))
                jpath = self._arm0_contract_json_path(args.get("json_path"))
                if not jpath:
                    return "Error: contract_pages.json not found.", 1
                data = json.loads(jpath.read_text(encoding="utf-8"))
                hits = []
                pages_list = data.get("pages", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
                for pg in pages_list:
                    if not isinstance(pg, dict):
                        continue
                    txt = str(pg.get("text", ""))
                    if kw and kw in txt.lower():
                        idx = txt.lower().find(kw)
                        snip = txt[max(0, idx - 80) : idx + 160].replace("\n", " ")
                        hits.append({"page_number": pg.get("page_number"), "snippet": snip})
                        if len(hits) >= max_hits:
                            break
                return json.dumps(hits, indent=2), 0

            if name == "write_findings":
                raw_f = args.get("findings_json")
                if raw_f is None:
                    raw_f = args.get("findings")
                if raw_f is None:
                    return "Error: findings_json is required.", 1
                out_path, count = self._arm0_save_findings(raw_f, append=bool(args.get("append", False)))
                return f"Saved {count} finding(s) to {out_path.name}.", 0

            if name == "submit_audit_report":
                raw_f = args.get("findings_json")
                if raw_f is None:
                    raw_f = args.get("findings")
                saved_note = ""
                if raw_f is not None:
                    try:
                        out_path, count = self._arm0_save_findings(raw_f, append=False)
                        saved_note = f" (saved {count} finding(s) to {out_path.name})"
                    except Exception as save_exc:
                        saved_note = f" (failed to parse findings_json: {save_exc})"
                return f"SUBMITTED{saved_note}: {args.get('summary', '')}", 0

            # Remaining decoy tools return structured guidance mimicking real flat APIs
            return (
                json.dumps(
                    {
                        "tool": name,
                        "status": "unsupported_in_local_offline_stub",
                        "hint": "Use run_sqlite_query, get_sqlite_schema, read_file_lines, search_contract_keywords, read_contract_page_json, write_findings, or submit_audit_report.",
                        "received_args": args,
                    }
                ),
                0,
            )
        except Exception as exc:
            return f"Tool error ({name}): {exc}", 1

    # ------------------------------------------------------------------
    # Expand Tool Execution (Arms 2-4)
    # ------------------------------------------------------------------

    def _execute_expand_tool(self, args: dict[str, Any]) -> tuple[str, int]:
        if args.get("toc"):
            toc = self.memory.get_contract_toc(include_subsections=False)
            return json.dumps({"ok": True, "kind": "toc", "articles": toc}, ensure_ascii=False, indent=2), 0

        if args.get("contract_query"):
            hits = self.memory.search_contract(
                query=str(args["contract_query"]),
                limit=int(args.get("limit") or 6),
                system1=self.system1 if self.s1_enabled else None,
            )
            return json.dumps({"ok": True, "kind": "contract_search", "hits": hits}, ensure_ascii=False, indent=2), 0

        res = self.memory.expand(
            blob_id=args.get("blob_id"),
            node_id=args.get("node_id"),
            page_num=args.get("page_num"),
            start_line=int(args.get("start_line") or 1),
            max_lines=int(args.get("max_lines") or 80),
        )
        text = json.dumps(res, ensure_ascii=False, indent=2)
        if len(text) > max(4000, self.config.max_inline_chars * 2):
            text = text[: max(4000, self.config.max_inline_chars * 2)] + "\n... [slice truncated; pass smaller max_lines]"
        return text, 0 if res.get("ok") else 1

    # ------------------------------------------------------------------
    # Message Assembly (Sliding Window vs Epoch-Pinned O(log N) Tree)
    # ------------------------------------------------------------------

    def _build_messages(
        self,
        system_prompt: str,
        task_prompt: str,
        sliding_history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if self.tree_memory_enabled:
            messages.append({"role": "user", "content": task_prompt})
            base_tokens = max(1, (len(system_prompt) + len(task_prompt) + 3) // 4)
            messages.extend(
                self.memory.render_pinned_messages(
                    single_tool_cli=self.config.pure_single_tool,
                    base_tokens=base_tokens,
                )
            )
            return messages

        # Arms 0 & 1: naive sliding window (drops old history once exceeding window)
        messages.append({"role": "user", "content": task_prompt})
        max_msgs = max(2, self.config.sliding_window_turns * 2)
        if len(sliding_history) > max_msgs:
            messages.extend(sliding_history[-max_msgs:])
        else:
            messages.extend(sliding_history)
        return messages

    # ------------------------------------------------------------------
    # Pre-Submit Critic Gate & Mid-Run Pivot Helpers
    # ------------------------------------------------------------------

    def _check_submit_critic(
        self,
        turn: int,
        resolved_run_id: str,
        recent_bash_outputs: list[dict[str, Any]],
        checkpoints: WorkspaceCheckpointManager | None,
        last_verification_signal: VerificationSignal | None,
        submit_critic_rejections: int,
    ) -> tuple[bool, float | None]:
        """System-1 pre-submit critic gate.

        Returns `(allowed, prob)`. Never rejects when the current workspace state already
        has a clean verification pass (`exit_code == 0` with `0` failures).
        """
        if (
            not self.config.enable_submit_critic
            or not self.s1_enabled
            or self.system1 is None
            or turn >= self.config.max_turns
            or submit_critic_rejections >= MAX_SUBMIT_CRITIC_REJECTIONS
        ):
            return True, None

        # Safety guard: never gaslight a cleanly verified passing run
        if checkpoints is not None and checkpoints.current_is_clean_pass():
            return True, 1.0
        if checkpoints is None and last_verification_signal is not None and last_verification_signal.clean_pass:
            return True, 1.0

        # Build concise evidence state from last 2-3 command outputs + verification status
        cur_sig = (
            checkpoints.current_record.signal
            if (checkpoints is not None and checkpoints.current_record is not None)
            else last_verification_signal
        )
        if cur_sig is not None:
            ver_state = f"failed ({cur_sig.summary})" if not cur_sig.clean_pass else f"passed ({cur_sig.summary})"
        elif checkpoints is not None and checkpoints.current_record is not None and checkpoints.current_record.turn > 0:
            ver_state = "unverified_edits (workspace files modified without a passing verification run afterward)"
        else:
            ver_state = "no_verification_signal"

        blocks: list[str] = [f"verification_state: {ver_state}"]
        for item in recent_bash_outputs[-3:]:
            cmd_preview = str(item.get("command") or "")[:240]
            rc = item.get("exit_code", 0)
            out_preview = str(item.get("output") or "")[-700:]
            blocks.append(f"[Turn {item.get('turn')}] $ {cmd_preview}\nexit_code={rc}\n{out_preview}")
        state = "\n\n".join(blocks)

        statement = (
            "Based on the recent command outputs, did the agent verify its changes cleanly "
            "with zero remaining errors or failing tests?"
        )
        t0 = time.perf_counter()
        try:
            res = self.system1.noul_batch([state], statement=statement, batch_size=1)[0]
            prob = float(res.probability)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        except Exception:
            return True, None

        if prob < self.config.submit_critic_threshold:
            self.ledger.log_event(
                run_id=resolved_run_id,
                turn=turn,
                event_type="submit_critic_reject",
                allowed=False,
                s1_details={
                    "prob": round(prob, 4),
                    "threshold": self.config.submit_critic_threshold,
                    "verification_state": ver_state,
                    "rejection_count": submit_critic_rejections + 1,
                    "backend": self.system1.backend.name,
                },
                elapsed_ms=elapsed_ms,
                output_preview=state[:400],
            )
            return False, prob

        return True, prob

    def _build_branch_pivot_handoff(
        self,
        checkpoints: WorkspaceCheckpointManager | None,
        last_failing_bash: dict[str, Any] | None,
        restored_cp_id: str | None,
        remaining_turns: int,
    ) -> str:
        """Build a concise deterministic fresh-context handoff for Branch 2."""
        parts: list[str] = [
            f"[Fresh-Context Branch Pivot — {remaining_turns} turns remaining]"
        ]
        ws_snap = build_workspace_snapshot(self.config.workspace_dir, max_files=40)
        if ws_snap:
            parts.append(ws_snap)
        if checkpoints is not None and checkpoints.best_record is not None:
            best = checkpoints.best_record
            best_summary = best.signal.summary if best.signal else "captured"
            if restored_cp_id:
                parts.append(
                    f"Restored cleanest known checkpoint `{restored_cp_id}` ({best_summary})."
                )
            else:
                parts.append(
                    f"Current workspace is at best known checkpoint `{best.checkpoint_id}` ({best_summary})."
                )
        if last_failing_bash is not None:
            cmd = str(last_failing_bash.get("command") or "")[:300]
            rc = last_failing_bash.get("exit_code")
            out_tail = str(last_failing_bash.get("output") or "")[-2200:]
            parts.append(
                f"Last failing command (Turn {last_failing_bash.get('turn')}, exit_code={rc}):\n"
                f"$ {cmd}\n{out_tail}"
            )
        parts.append(
            "Start fresh from this clean workspace state. Diagnose the remaining failure directly, "
            "inspect the relevant file(s), apply a clean fix, and verify before submitting."
        )
        return "\n\n".join(parts)

    # ------------------------------------------------------------------
    # Main Agent Loop
    # ------------------------------------------------------------------

    def run(
        self,
        task_prompt: str,
        task_id: str | None = None,
        run_id: str | None = None,
    ) -> RunResult:
        t_start = time.perf_counter()
        # Isolated per-run resources: reuse the provisional set prepared in __init__ only when it is
        # still unused and matches the requested run_id; otherwise build a fresh set (B-H7).
        if run_id is None:
            if self._run_resources_used or self._run_key is None:
                self._prepare_run_resources(self._new_run_id())
            resolved_run_id = str(self._run_key)
        else:
            resolved_run_id = run_id
            if self._run_resources_used or self._run_key != run_id:
                self._prepare_run_resources(run_id)
        self._run_resources_used = True
        assert self.memory is not None and self.sandbox is not None and self.run_state_dir is not None
        resolved_task_id = task_id or "default_task"
        tools = self._tools_for_arm()
        text_bash_mode = self._is_text_based_bash()
        llm_tools = None if text_bash_mode else tools
        system_prompt = _build_system_prompt(self.config, self.has_contract_index)

        # Turn-0 deterministic workspace file snapshot (saves blind directory-listing turns)
        effective_task_prompt = task_prompt
        if self.config.enable_workspace_snapshot:
            ws_snapshot = build_workspace_snapshot(self.config.workspace_dir, max_files=40)
            if ws_snapshot:
                effective_task_prompt = f"{ws_snapshot}\n\n{task_prompt}"

        # Automatic workspace checkpointing & anti-regression manager (writable workspaces only)
        checkpoints: WorkspaceCheckpointManager | None = None
        if self.config.workspace_rw and self.config.enable_checkpointing:
            checkpoints = WorkspaceCheckpointManager(
                workspace_dir=self.config.workspace_dir,
                state_dir=self.run_state_dir,
            )

        self.llm.reset_tracking()
        if self.escalation_client is not None and self.escalation_client is not self.llm:
            self.escalation_client.reset_tracking()
        self.ledger.start_run(
            run_id=resolved_run_id,
            arm=self.config.arm,
            model=self.llm.model,
            task_id=resolved_task_id,
            config={
                "arm": self.config.arm,
                "max_turns": self.config.max_turns,
                "branch_factor": self.config.branch_factor,
                "tree_activate_tokens": self.config.tree_activate_tokens,
                "max_inline_chars": self.config.max_inline_chars,
                "use_bwrap": self.config.use_bwrap,
                "s1_enabled": self.s1_enabled,
                "tree_memory_enabled": self.tree_memory_enabled,
                "pure_single_tool": self.config.pure_single_tool,
                "text_based_bash": text_bash_mode,
                "enable_workspace_snapshot": self.config.enable_workspace_snapshot,
                "enable_checkpointing": self.config.enable_checkpointing,
                "enable_submit_critic": self.config.enable_submit_critic,
                "enable_branch_pivot": self.config.enable_branch_pivot,
                "tool_count": 0 if text_bash_mode else len(tools),
            },
        )

        sliding_history: list[dict[str, str]] = []
        recent_actions: list[dict[str, Any]] = []
        recent_bash_outputs: list[dict[str, Any]] = []
        last_verification_signal: VerificationSignal | None = None
        last_failing_bash: dict[str, Any] | None = None
        blocked_commands = 0
        loop_nudges = 0
        escalations = 0
        consecutive_format_errors = 0
        total_format_errors = 0
        failed_command_count = 0
        turns_since_progress = 0
        checkpoint_restores = 0
        submit_critic_rejections = 0
        branch_pivots = 0
        file_edit_count = 0
        failed_verification_count = 0
        final_answer = ""
        status = "completed"
        turn_num = 0

        for turn in range(1, self.config.max_turns + 1):
            turn_num = turn
            improved_this_turn = False
            messages = self._build_messages(system_prompt, effective_task_prompt, sliding_history)

            # Optional Arm 4 escalation when stuck twice
            active_client = self.llm
            if (
                self.config.arm == ARM_4_HYBRID_ESCALATION
                and self.escalation_client is not None
                and loop_nudges >= 2
            ):
                active_client = self.escalation_client
                escalations += 1

            try:
                resp: LLMResponse = active_client.chat(
                    messages=messages,
                    tools=llm_tools,
                    fallback_allowed_tools=["bash"] if text_bash_mode else None,
                    prefer_bash_fence=text_bash_mode,
                    first_bash_only=text_bash_mode,
                )
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                status = "llm_error"
                final_answer = f"[LLM_ERROR] {err_msg}"
                self.ledger.log_event(
                    run_id=resolved_run_id,
                    turn=turn,
                    event_type="llm_error",
                    output_preview=err_msg[:400],
                )
                break

            # Backward-compatible handler: if a legacy caller/model explicitly emits an `expand`
            # JSON/XML tool call while running in pure_single_tool mode, still honor it cleanly.
            if (
                not resp.tool_calls
                and self.tree_memory_enabled
                and self.config.pure_single_tool
                and resp.content
            ):
                legacy_expand = parse_fallback_tool_calls(
                    resp.content,
                    allowed_tools=["expand"],
                    allow_bash_fence_fallback=False,
                )
                if legacy_expand:
                    resp.tool_calls = legacy_expand

            self.ledger.log_event(
                run_id=resolved_run_id,
                turn=turn,
                event_type="llm_call",
                tool_name=",".join(tc.name for tc in resp.tool_calls) if resp.tool_calls else None,
                command_or_args=json.dumps([{"name": tc.name, "args": tc.arguments} for tc in resp.tool_calls], ensure_ascii=False)
                if resp.tool_calls
                else None,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                cached_tokens=resp.cached_prompt_tokens,
                prefix_hit_ratio=resp.prefix_match_ratio,
                peak_context_tokens=active_client.stats.peak_context_tokens,
                elapsed_ms=resp.latency_ms,
                output_preview=resp.content[:400],
            )

            # Enforce single ```bash block per turn in text_based_bash mode:
            # - Reject >1 bash blocks (prevents multi-turn hallucinated monologues)
            # - Trim trailing hallucinated output after a single valid ```bash block
            if text_bash_mode and self.config.strict_single_bash_block and resp.content:
                bash_matches = find_bash_fences(resp.content)
                if len(bash_matches) > 1:
                    consecutive_format_errors += 1
                    total_format_errors += 1
                    turns_since_progress += 1
                    multi_err_msg = (
                        f"Format error: found {len(bash_matches)} ```bash blocks in one response. "
                        "Output EXACTLY ONE ```bash ... ``` command block per turn and wait for real execution output."
                    )
                    trimmed_err_reply = resp.content[: bash_matches[0].end()].strip()
                    if self.tree_memory_enabled:
                        self.memory.add_turn("assistant", trimmed_err_reply)
                    else:
                        sliding_history.append({"role": "assistant", "content": trimmed_err_reply})
                    self.ledger.log_event(
                        run_id=resolved_run_id,
                        turn=turn,
                        event_type="format_error",
                        s1_details={
                            "reason": "multiple_bash_blocks",
                            "bash_block_count": len(bash_matches),
                            "consecutive_format_errors": consecutive_format_errors,
                            "max_consecutive_format_errors": MAX_CONSECUTIVE_FORMAT_ERRORS,
                        },
                        output_preview=(resp.content or "")[:400],
                    )
                    if consecutive_format_errors >= MAX_CONSECUTIVE_FORMAT_ERRORS:
                        status = "format_error_limit"
                        final_answer = resp.content.strip() or "[FORMAT_ERROR_LIMIT]"
                        break
                    if self.tree_memory_enabled:
                        self.memory.add_turn("user", multi_err_msg)
                    else:
                        sliding_history.append({"role": "user", "content": multi_err_msg})
                    continue

            # Record assistant message
            assistant_text = resp.content or ""
            if (
                text_bash_mode
                and self.config.strict_single_bash_block
                and resp.tool_calls
                and assistant_text
            ):
                bash_matches = find_bash_fences(assistant_text)
                if len(bash_matches) == 1:
                    assistant_text = assistant_text[: bash_matches[0].end()].strip()
            if resp.tool_calls and not assistant_text:
                assistant_text = json.dumps(
                    [{"tool": tc.name, "arguments": tc.arguments} for tc in resp.tool_calls],
                    ensure_ascii=False,
                )

            if not resp.tool_calls:
                prose_submit = text_bash_mode and _prose_has_sentinel_line(resp.content or "")
                if not text_bash_mode or prose_submit:
                    if prose_submit:
                        critic_ok, _critic_prob = self._check_submit_critic(
                            turn=turn,
                            resolved_run_id=resolved_run_id,
                            recent_bash_outputs=recent_bash_outputs,
                            checkpoints=checkpoints,
                            last_verification_signal=last_verification_signal,
                            submit_critic_rejections=submit_critic_rejections,
                        )
                        if not critic_ok:
                            submit_critic_rejections += 1
                            turns_since_progress += 1
                            if self.tree_memory_enabled:
                                self.memory.add_turn("assistant", assistant_text)
                                self.memory.add_turn("user", SUBMIT_CRITIC_NUDGE)
                            else:
                                sliding_history.append({"role": "assistant", "content": assistant_text})
                                sliding_history.append({"role": "user", "content": SUBMIT_CRITIC_NUDGE})
                            continue
                    final_answer = resp.content.strip()
                    if self.tree_memory_enabled:
                        self.memory.add_turn("assistant", final_answer)
                    else:
                        sliding_history.append({"role": "assistant", "content": final_answer})
                    break

                # In text_based_bash mode, a reply without a ```bash block and without the explicit
                # completion sentinel is a format error (e.g. prose or a code snippet), not completion.
                consecutive_format_errors += 1
                total_format_errors += 1
                turns_since_progress += 1
                if self.tree_memory_enabled:
                    self.memory.add_turn("assistant", assistant_text)
                else:
                    sliding_history.append({"role": "assistant", "content": assistant_text})
                self.ledger.log_event(
                    run_id=resolved_run_id,
                    turn=turn,
                    event_type="format_error",
                    s1_details={
                        "consecutive_format_errors": consecutive_format_errors,
                        "max_consecutive_format_errors": MAX_CONSECUTIVE_FORMAT_ERRORS,
                    },
                    output_preview=(resp.content or "")[:400],
                )
                if consecutive_format_errors >= MAX_CONSECUTIVE_FORMAT_ERRORS:
                    status = "format_error_limit"
                    final_answer = resp.content.strip() or "[FORMAT_ERROR_LIMIT]"
                    break
                if self.tree_memory_enabled:
                    self.memory.add_turn("user", FORMAT_ERROR_REPROMPT)
                else:
                    sliding_history.append({"role": "user", "content": FORMAT_ERROR_REPROMPT})
                continue

            if self.tree_memory_enabled:
                self.memory.add_turn("assistant", assistant_text)
            else:
                sliding_history.append({"role": "assistant", "content": assistant_text})

            # Execute tool calls
            submitted_final = False
            for tc in resp.tool_calls:
                t_tool = time.perf_counter()
                if tc.name == "bash" and self.config.arm != ARM_0_FLAT_BASELINE:
                    consecutive_format_errors = 0
                    cmd = str(tc.arguments.get("command") or "")
                    exec_res: ExecResult = self.sandbox.run(cmd)
                    if not exec_res.allowed:
                        blocked_commands += 1
                    obs_text = exec_res.inline_output
                    exit_code = exec_res.exit_code
                    blob_id = exec_res.blob_id
                    risk_prob = exec_res.safety_verdict.risk_prob if exec_res.safety_verdict else None
                    s1_details = (
                        {
                            "reason": exec_res.safety_verdict.reason,
                            "hard_blocked": exec_res.safety_verdict.hard_blocked,
                            "backend": exec_res.safety_verdict.backend,
                        }
                        if exec_res.safety_verdict
                        else None
                    )
                    self.ledger.log_event(
                        run_id=resolved_run_id,
                        turn=turn,
                        event_type="bash_exec" if exec_res.allowed else "safety_block",
                        tool_name="bash",
                        command_or_args=cmd,
                        allowed=exec_res.allowed,
                        s1_risk_prob=risk_prob,
                        s1_details=s1_details,
                        exit_code=exit_code,
                        blob_id=blob_id,
                        elapsed_ms=exec_res.elapsed_ms,
                        output_preview=obs_text[:400],
                    )
                    recent_actions.append(
                        {
                            "tool": "bash",
                            "command": cmd,
                            "exit_code": exit_code,
                            "output_preview": obs_text[:160],
                        }
                    )
                    bash_obs_rec = {
                        "turn": turn,
                        "command": cmd,
                        "exit_code": exit_code,
                        "allowed": exec_res.allowed,
                        "output": obs_text[:2400],
                    }
                    recent_bash_outputs.append(bash_obs_rec)
                    if not exec_res.allowed or exit_code != 0:
                        failed_command_count += 1
                        last_failing_bash = bash_obs_rec

                    # Automatic workspace checkpointing & general verification signal tracking
                    if exec_res.allowed:
                        if checkpoints is not None:
                            new_cp = checkpoints.capture_if_modified(turn)
                            if new_cp is not None:
                                file_edit_count += 1
                                last_verification_signal = None
                        sig = parse_verification_signal(
                            cmd,
                            exit_code,
                            exec_res.stdout or "",
                            exec_res.stderr or "",
                        )
                        if sig is not None:
                            if checkpoints is not None:
                                improved, sig = checkpoints.record_verification(
                                    sig,
                                    command=cmd,
                                    output_text=(exec_res.stdout or "") + "\n" + (exec_res.stderr or ""),
                                    system1=self.system1 if self.s1_enabled else None,
                                )
                                if improved:
                                    improved_this_turn = True
                            last_verification_signal = sig
                            if not sig.clean_pass:
                                failed_verification_count += 1
                                last_failing_bash = bash_obs_rec

                    if self.tree_memory_enabled:
                        self.memory.add_turn("tool", obs_text, tool_name="bash", blob_id=blob_id)
                    else:
                        sliding_history.append({"role": "user", "content": f"[TOOL_RESULT:bash]\n{obs_text}"})

                    if (
                        text_bash_mode
                        and exec_res.allowed
                        and exit_code == 0
                        and _stdout_has_sentinel_line(exec_res.stdout or "")
                        and _command_emits_sentinel(cmd)
                    ):
                        critic_ok, _critic_prob = self._check_submit_critic(
                            turn=turn,
                            resolved_run_id=resolved_run_id,
                            recent_bash_outputs=recent_bash_outputs,
                            checkpoints=checkpoints,
                            last_verification_signal=last_verification_signal,
                            submit_critic_rejections=submit_critic_rejections,
                        )
                        if not critic_ok:
                            submit_critic_rejections += 1
                            if self.tree_memory_enabled:
                                self.memory.add_turn("user", SUBMIT_CRITIC_NUDGE)
                            else:
                                sliding_history.append({"role": "user", "content": SUBMIT_CRITIC_NUDGE})
                            break

                        stdout_clean = (exec_res.stdout or "").strip()
                        if assistant_text.strip() and stdout_clean and stdout_clean != COMPLETION_SENTINEL:
                            final_answer = f"{assistant_text.strip()}\n\n{stdout_clean}"
                        else:
                            final_answer = assistant_text.strip() or stdout_clean
                        submitted_final = True
                        break

                elif tc.name == "expand" and self.tree_memory_enabled:
                    consecutive_format_errors = 0
                    obs_text, exit_code = self._execute_expand_tool(tc.arguments)
                    elapsed = (time.perf_counter() - t_tool) * 1000.0
                    self.ledger.log_event(
                        run_id=resolved_run_id,
                        turn=turn,
                        event_type="memory_expand",
                        tool_name="expand",
                        command_or_args=json.dumps(tc.arguments, ensure_ascii=False),
                        allowed=True,
                        exit_code=exit_code,
                        elapsed_ms=elapsed,
                        output_preview=obs_text[:400],
                    )
                    recent_actions.append(
                        {
                            "tool": "expand",
                            "args": json.dumps(tc.arguments, sort_keys=True),
                            "exit_code": exit_code,
                            "output_preview": obs_text[:160],
                        }
                    )
                    self.memory.add_turn("tool", obs_text, tool_name="expand")

                elif self.config.arm == ARM_0_FLAT_BASELINE:
                    obs_text, exit_code = self._execute_arm0_tool(tc)
                    elapsed = (time.perf_counter() - t_tool) * 1000.0
                    self.ledger.log_event(
                        run_id=resolved_run_id,
                        turn=turn,
                        event_type="flat_tool",
                        tool_name=tc.name,
                        command_or_args=json.dumps(tc.arguments, ensure_ascii=False),
                        allowed=True,
                        exit_code=exit_code,
                        elapsed_ms=elapsed,
                        output_preview=obs_text[:400],
                    )
                    sliding_history.append({"role": "user", "content": f"[TOOL_RESULT:{tc.name}]\n{obs_text}"})
                    if tc.name == "submit_audit_report":
                        final_answer = str(tc.arguments.get("summary") or obs_text)
                        submitted_final = True
                        break
                else:
                    obs_text = f"Unknown or disallowed tool '{tc.name}' for arm '{self.config.arm}'."
                    if self.tree_memory_enabled:
                        self.memory.add_turn("tool", obs_text, tool_name=tc.name)
                    else:
                        sliding_history.append({"role": "user", "content": obs_text})

            if submitted_final:
                break

            if improved_this_turn:
                turns_since_progress = 0
            else:
                turns_since_progress += 1

            # Arm 3 / 4: Loop Detector (deterministic heuristics by default; optional fine-tuned semantic Noul)
            if self.s1_enabled and self.system1 is not None and len(recent_actions) >= 3:
                lv: LoopVerdict = self.system1.detect_loop(
                    recent_actions,
                    threshold=self.config.loop_threshold,
                    use_semantic=self.config.semantic_loop_detection,
                )
                self.ledger.log_event(
                    run_id=resolved_run_id,
                    turn=turn,
                    event_type="loop_check",
                    s1_loop_prob=lv.probability,
                    s1_details={
                        "is_loop": lv.is_loop,
                        "heuristic_triggered": lv.heuristic_triggered,
                        "reason": lv.reason,
                        "backend": lv.backend,
                    },
                    elapsed_ms=lv.latency_ms,
                )
                if lv.is_loop:
                    loop_nudges += 1
                    nudge = (
                        "Loop detected: you repeated a similar/failing command. "
                        "Inspect the actual file/error and try a meaningfully different bash command (or finish if done)."
                    )
                    self.memory.add_turn("user", nudge)

            # Same-Budget Mid-Run Fresh-Context Branch Pivot (at most 1 pivot, strictly inside max_turns)
            pivot_turn = max(3, int(round(self.config.max_turns * 0.6)))
            has_clean_pass = (
                checkpoints.has_clean_pass()
                if checkpoints is not None
                else bool(last_verification_signal and last_verification_signal.clean_pass)
            )
            if (
                self.config.enable_branch_pivot
                and self.config.workspace_rw
                and self.config.max_turns >= 5
                and branch_pivots == 0
                and turn >= pivot_turn
                and turn < self.config.max_turns - 1
                and not has_clean_pass
                and len(recent_bash_outputs) >= 1
                # Only pivot after real work: at least one file edit or one failing verification.
                and (file_edit_count >= 1 or failed_verification_count >= 1)
                and (
                    turns_since_progress >= 2
                    or loop_nudges > 0
                    or failed_command_count >= 3
                    or total_format_errors >= 2
                )
            ):
                restored_cp_id: str | None = None
                if (
                    checkpoints is not None
                    and checkpoints.best_checkpoint_id is not None
                    and checkpoints.best_checkpoint_id != checkpoints.current_checkpoint_id
                ):
                    checkpoints.restore_checkpoint(checkpoints.best_checkpoint_id)
                    restored_cp_id = checkpoints.best_checkpoint_id

                remaining_turns = self.config.max_turns - turn
                handoff_msg = self._build_branch_pivot_handoff(
                    checkpoints=checkpoints,
                    last_failing_bash=last_failing_bash,
                    restored_cp_id=restored_cp_id,
                    remaining_turns=remaining_turns,
                )
                branch_start_tid: int | None = None
                if self.tree_memory_enabled:
                    branch_start_tid = self.memory.start_fresh_branch()
                    self.memory.add_turn("user", handoff_msg)
                else:
                    sliding_history = [{"role": "user", "content": handoff_msg}]

                recent_actions.clear()
                # Branch 2 starts clean: Branch-1 outputs must not leak into the submit critic or a
                # second handoff, and stale verification state must not gate Branch-2 decisions.
                recent_bash_outputs.clear()
                last_failing_bash = None
                last_verification_signal = None
                consecutive_format_errors = 0
                turns_since_progress = 0
                branch_pivots += 1

                reasons: list[str] = []
                if loop_nudges > 0:
                    reasons.append("loop_detected")
                if failed_command_count >= 3:
                    reasons.append("noisy_failures")
                if total_format_errors >= 2:
                    reasons.append("format_errors")
                if not reasons:
                    reasons.append("stalled_without_progress")

                self.ledger.log_event(
                    run_id=resolved_run_id,
                    turn=turn,
                    event_type="branch_pivot",
                    s1_details={
                        "pivot_turn": turn,
                        "remaining_turns": remaining_turns,
                        "restored_checkpoint_id": restored_cp_id,
                        "best_checkpoint_id": checkpoints.best_checkpoint_id if checkpoints else None,
                        "best_signal": (
                            checkpoints.best_record.signal.to_dict()
                            if (checkpoints and checkpoints.best_record and checkpoints.best_record.signal)
                            else None
                        ),
                        "branch_start_turn_id": branch_start_tid,
                        "trigger_reasons": reasons,
                    },
                    output_preview=handoff_msg[:400],
                )
        else:
            status = "max_turns_reached"
            if not final_answer:
                final_answer = "[MAX_TURNS_REACHED]"

        # Automatic Anti-Regression Guard: restore best verified checkpoint if final workspace regressed
        if checkpoints is not None:
            should_restore, restore_reason = checkpoints.should_restore_best()
            if should_restore and checkpoints.best_checkpoint_id is not None:
                prev_cp_id = checkpoints.current_checkpoint_id
                prev_sig = (
                    checkpoints.current_record.signal.to_dict()
                    if (checkpoints.current_record and checkpoints.current_record.signal)
                    else None
                )
                restore_info = checkpoints.restore_checkpoint(checkpoints.best_checkpoint_id)
                checkpoint_restores += 1
                self.ledger.log_event(
                    run_id=resolved_run_id,
                    turn=turn_num,
                    event_type="checkpoint_restore",
                    s1_details={
                        **restore_info,
                        "previous_checkpoint_id": prev_cp_id,
                        "previous_signal": prev_sig,
                        "reason": restore_reason,
                    },
                    output_preview=f"Restored {checkpoints.best_checkpoint_id}: {restore_reason}"[:400],
                )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        s1_stats = self.system1.stats.to_dict() if self.system1 is not None else {}
        # Aggregate primary + escalation LLM usage so escalated tokens are never dropped (B-H4)
        llm_stats = _aggregate_llm_stats([self.llm, self.escalation_client])
        llm_stats["primary"] = self.llm.stats.to_dict()
        llm_stats["escalation"] = (
            self.escalation_client.stats.to_dict()
            if (self.escalation_client is not None and self.escalation_client is not self.llm)
            else None
        )
        mem_stats = self.memory.stats()
        mem_stats["run_state_dir"] = str(self.run_state_dir)
        if checkpoints is not None:
            mem_stats["checkpoints"] = checkpoints.stats()

        self.ledger.finish_run(
            run_id=resolved_run_id,
            status=status,
            final_answer=final_answer,
            total_turns=turn_num,
            total_prompt_tokens=llm_stats["prompt_tokens"],
            total_completion_tokens=llm_stats["completion_tokens"],
            total_cached_tokens=llm_stats["cached_prompt_tokens"],
            mean_prefix_hit_ratio=llm_stats["mean_prefix_match_ratio"],
            peak_context_tokens=llm_stats["peak_context_tokens"],
            total_s1_calls=self.system1.stats.calls if self.system1 else 0,
            total_s1_items=self.system1.stats.items_scored if self.system1 else 0,
            total_blocked_cmds=blocked_commands,
            total_loop_nudges=loop_nudges,
            elapsed_ms=elapsed_ms,
        )

        return RunResult(
            run_id=resolved_run_id,
            arm=self.config.arm,
            task_id=resolved_task_id,
            status=status,
            final_answer=final_answer,
            turns=turn_num,
            llm_stats=llm_stats,
            system1_stats=s1_stats,
            memory_stats=mem_stats,
            blocked_commands=blocked_commands,
            loop_nudges=loop_nudges,
            escalations=escalations,
            elapsed_ms=round(elapsed_ms, 2),
            receipts_db_path=str(self.receipts_db_path),
            checkpoint_restores=checkpoint_restores,
            submit_critic_rejections=submit_critic_rejections,
            branch_pivots=branch_pivots,
        )
