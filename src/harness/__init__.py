"""DidItHappen — 100% Offline Forensic Document & Ledger Audit Engine:
1. Messy-Folder & AIA G702/G703 Pay-App Ingester (`ingest.py`, `pay_app.py`)
2. Lossless O(log N) Contract Blackboard & Page Index (`tree_memory.py`, `offline_audit.py`)
3. Local ModernBERT v2 / Laya / Gemini Decision 2 System-1 Triage (`system1.py`, `s1_cli.py`)
4. Declarative Rulebook Audit Engine + Clickable Proof Packet + Local Web UI (`rulebook.py`, `rulebook_creator.py`, `proof_packet.py`, `web_ui.py`)
"""

from .cli import check_health
from .gmp_audit_engine import (
    collect_page_proofs,
    run_construction_gmp_audit,
)
from .ingest import IngestReport, ingest_folder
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
    "AtomicClause",
    "AuditReport",
    "ChoiceResult",
    "CreatorStats",
    "GeminiDecision2Backend",
    "HeuristicBackend",
    "IngestReport",
    "LayaBackend",
    "LocalHarnessMCPServer",
    "LoopVerdict",
    "MCP_TOOLS",
    "ModernBertLocalBackend",
    "NoulResult",
    "RulebookDraftResult",
    "SafetyVerdict",
    "System1Backend",
    "System1Client",
    "System1Stats",
    "TreeMemory",
    "UnmappedClause",
    "check_hard_safety_rules",
    "check_health",
    "collect_page_proofs",
    "create_rulebook_draft",
    "extract_deterministic_facts",
    "ingest_folder",
    "load_rulebook",
    "profile_ledger_sqlite",
    "render_proof_packet",
    "run_construction_gmp_audit",
    "run_rulebook_audit",
    "screen_contract_pages",
    "validate_rulebook",
]
