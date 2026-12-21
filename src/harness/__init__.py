"""DidItHappen / 3-Pillar Local System-1 Harness:
1. Sandboxed 1-tool `bash` Code Mode (`sandbox.py`)
2. Epoch-pinned O(log N) Lossless Tree Memory + Contract Page Index (`tree_memory.py`)
3. Local CUDA System 1 (`Laya`) & Google Gemini Decision 2 (`system1.py`, `s1_cli.py`)
4. Declarative Rulebook Audit Engine + Clickable Proof Packet (`rulebook.py`, `proof_packet.py`, `ingest.py`)
"""

from .agent import (
    ARM_0_FLAT_BASELINE,
    ARM_1_BASH_ONLY,
    ARM_2_BASH_TREE_MEMORY,
    ARM_3_FULL_TRIO,
    ARM_4_HYBRID_ESCALATION,
    VALID_ARMS,
    HarnessAgent,
    HarnessConfig,
    ReceiptLedger,
    RunResult,
    build_arm0_bloated_tools,
)
from .gmp_audit_engine import (
    collect_page_proofs,
    run_construction_gmp_audit,
)
from .checkpoints import (
    CheckpointRecord,
    VerificationSignal,
    WorkspaceCheckpointManager,
    build_workspace_snapshot,
    compute_workspace_manifest,
    parse_verification_signal,
)
from .cli import check_health
from .ingest import IngestReport, ingest_folder
from .llm_client import (
    LLMResponse,
    LLMStats,
    OpenAICompatibleClient,
    ToolCall,
    canonicalize_prompt,
    common_prefix_len,
    parse_fallback_tool_calls,
)
from .mcp_server import LocalHarnessMCPServer, MCP_TOOLS
from .proof_packet import render_proof_packet
from .rulebook import AuditReport, load_rulebook, run_rulebook_audit, validate_rulebook
from .rulebook_creator import (
    AtomicClause,
    CreatorStats,
    RulebookDraftResult,
    UnmappedClause,
    create_rulebook_draft,
    profile_ledger_sqlite,
    screen_contract_pages,
)
from .sandbox import BashSandbox, ExecResult
from .system1 import (
    ChoiceResult,
    GeminiDecision2Backend,
    HeuristicBackend,
    LayaBackend,
    LoopVerdict,
    ModernBertLocalBackend,
    NoulResult,
    SafetyVerdict,
    System1Backend,
    System1Client,
    System1Stats,
    check_hard_safety_rules,
)
from .tree_memory import TreeMemory, extract_deterministic_facts

__all__ = [
    "ARM_0_FLAT_BASELINE",
    "ARM_1_BASH_ONLY",
    "ARM_2_BASH_TREE_MEMORY",
    "ARM_3_FULL_TRIO",
    "ARM_4_HYBRID_ESCALATION",
    "VALID_ARMS",
    "AtomicClause",
    "AuditReport",
    "BashSandbox",
    "CheckpointRecord",
    "ChoiceResult",
    "CreatorStats",
    "ExecResult",
    "GeminiDecision2Backend",
    "HarnessAgent",
    "HarnessConfig",
    "HeuristicBackend",
    "IngestReport",
    "LLMResponse",
    "LLMStats",
    "LayaBackend",
    "LocalHarnessMCPServer",
    "LoopVerdict",
    "MCP_TOOLS",
    "ModernBertLocalBackend",
    "NoulResult",
    "OpenAICompatibleClient",
    "ReceiptLedger",
    "RulebookDraftResult",
    "RunResult",
    "SafetyVerdict",
    "System1Backend",
    "System1Client",
    "System1Stats",
    "ToolCall",
    "TreeMemory",
    "UnmappedClause",
    "VerificationSignal",
    "WorkspaceCheckpointManager",
    "build_arm0_bloated_tools",
    "build_workspace_snapshot",
    "canonicalize_prompt",
    "check_hard_safety_rules",
    "check_health",
    "collect_page_proofs",
    "common_prefix_len",
    "compute_workspace_manifest",
    "create_rulebook_draft",
    "extract_deterministic_facts",
    "ingest_folder",
    "load_rulebook",
    "parse_fallback_tool_calls",
    "parse_verification_signal",
    "profile_ledger_sqlite",
    "render_proof_packet",
    "run_construction_gmp_audit",
    "run_rulebook_audit",
    "screen_contract_pages",
    "validate_rulebook",
]
