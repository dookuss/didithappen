#!/usr/bin/env python3
"""ProofLedger Construction GMP Audit — Hybrid Engine CLI Wrapper.

Thin CLI wrapper delegating to `harness.gmp_audit_engine.run_construction_gmp_audit`
(backward-compatible alias `run_construction_gmp_audit`) so all forensic audit logic lives
in a single canonical module (`src/harness/gmp_audit_engine.py`) with zero duplication.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure `src/` is importable when run from repo root or anywhere else
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from harness.gmp_audit_engine import (  # noqa: E402
    discover_contract_citations,
    run_construction_gmp_audit,
    run_construction_gmp_audit,
)

# Backward-compatible callable alias
run_audit = run_construction_gmp_audit

__all__ = [
    "discover_contract_citations",
    "run_audit",
    "run_construction_gmp_audit",
    "run_construction_gmp_audit",
    "main",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ProofLedger Construction GMP Hybrid Audit Engine (thin CLI wrapper)."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=REPO_ROOT / "data" / "audit_workspace",
        help="Path to audit workspace directory containing contract_pages.json and audit_ledger.sqlite",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "results" / "construction_gmp_arm4_findings.json",
        help="Output path for findings JSON",
    )
    parser.add_argument(
        "--backend",
        default="laya",
        choices=("laya", "gemini_decision_2", "heuristic"),
        help="System-1 backend (default: laya)",
    )
    parser.add_argument(
        "--laya-url",
        default=None,
        help="Optional local Laya server URL (used only when --backend=laya; default http://127.0.0.1:8797)",
    )
    parser.add_argument("--laya-model", default="english", help="Pinned Laya model name")
    parser.add_argument("--batch-size", type=int, default=8, help="System-1 batch size")
    args = parser.parse_args()

    res = run_construction_gmp_audit(
        workspace_dir=args.workspace,
        out_path=args.out,
        laya_url=args.laya_url if args.backend == "laya" else None,
        laya_model=args.laya_model,
        s1_backend=args.backend,
        batch_size=args.batch_size,
    )
    tel = res["telemetry"]
    print("=== ProofLedger Construction GMP Hybrid Audit Complete ===")
    print(f"Output:         {args.out}")
    print(f"Backend:        {args.backend}")
    print(f"Wall-clock:     {tel['wall_clock_seconds']:.3f}s")
    print(f"Runtime cost:   ${res['runtime_cost_usd']:.6f}")
    print(f"Total findings: {tel['total_findings']} (${tel['total_flagged_overcharge_usd']:,.2f})")
    print(f"S1 stats:       {tel['laya_stats']}")
    health_after = tel.get("laya_health_after") or {}
    if health_after:
        print(
            f"S1 health:      device={health_after.get('device')} | "
            f"cpu_fallbacks={health_after.get('cpu_fallbacks')}"
        )
    print("Breakdown by trap_type:")
    for tt, info in sorted(tel["by_trap_type"].items()):
        print(f"  {tt:22s}: {info['count']:3d} findings | ${info['total_overcharge_usd']:12,.2f}")


if __name__ == "__main__":
    main()
