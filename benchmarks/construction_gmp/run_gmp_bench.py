#!/usr/bin/env python3
"""Lane A (Construction GMP) Benchmark Runner:
- Experiment A1: Zero-Shot Local CUDA Laya Bulk Classification on held-out `test_tx.jsonl` (500 rows)
  + Raw `/v1/systemone/batch` throughput benchmark on 2,000 real `audit_ledger.sqlite` rows.
- Experiment A2: End-to-End 4-Arm Local Small LLM Ablation on the full Construction GMP `audit_workspace/`
  (`qwen2.5-coder:3b` across Arms 0-3, plus optional `qwen2.5-coder:7b` on Arm 3).

Strict scientific integrity:
- ZERO ground-truth leakage into any prompt, workspace, or tool.
- Every arm receives an identical, isolated copy of `data/audit_workspace/` and the exact same task brief.
- Every arm's generated `findings.json` is graded deterministically by `benchmarks/construction_gmp/grade_audit.py`.
- All runs record immutable SQLite receipts (`receipts.db`) and report unfiltered, honest metrics.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
GMP_BENCH_DIR = Path(__file__).resolve().parent
if str(GMP_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(GMP_BENCH_DIR))

from grade_audit import grade_predictions, load_predictions
from harness import (
    ARM_0_FLAT_BASELINE,
    ARM_1_BASH_ONLY,
    ARM_2_BASH_TREE_MEMORY,
    ARM_3_FULL_TRIO,
    HarnessAgent,
    HarnessConfig,
    OpenAICompatibleClient,
    ReceiptLedger,
    System1Client,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

AUDIT_WORKSPACE_SRC = REPO_ROOT / "data" / "audit_workspace"
GROUND_TRUTH_PATH = REPO_ROOT / "data" / "ground_truth" / "construction_gmp_truth.json"
TEST_TX_PATH = REPO_ROOT / "data" / "laya_splits" / "test_tx.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "construction_gmp_runs"
A1_RESULT_PATH = RESULTS_DIR / "construction_gmp_laya_zeroshot.json"
A2_RESULT_PATH = RESULTS_DIR / "construction_gmp_4arm_ablation.json"

LAYA_CLASSES = (
    "trade_cost",
    "gc_creep",
    "duplicate_suspect",
    "allowance_or_markup_suspect",
)

FOUR_CLASS_CRITERIA: dict[str, str] = {
    "trade_cost": (
        "Direct field construction labor, materials, roadway, concrete, electrical, plumbing, or demolition work."
    ),
    "gc_creep": (
        "Home-office corporate overhead, headquarters IT, marketing luncheon, executive travel, or central administrative expense."
    ),
    "duplicate_suspect": (
        "Duplicate invoice re-entry or repeat charge for an earlier identical vendor and dollar amount."
    ),
    "allowance_or_markup_suspect": (
        "Excessive O&P markup percentage, CMAR fee markup, or allowance surplus diverted to buyout savings."
    ),
}

FOUR_CLASS_QUESTION = "Which audit category best describes this construction transaction?"

GC_CREEP_NOUL_STATEMENT = (
    "Is this transaction a home-office corporate overhead or general conditions administrative expense?"
)


# ---------------------------------------------------------------------------
# Experiment A1: Zero-Shot Local CUDA Laya Bulk Classification + Throughput
# ---------------------------------------------------------------------------


def format_laya_test_row(row: dict[str, Any]) -> str:
    lc = row.get("ledger_context") or {}
    dup_note = ""
    prior_cnt = int(lc.get("prior_same_vendor_amount_count") or 0)
    if prior_cnt > 0:
        days = lc.get("days_since_prior_match")
        prefix_txt = ", matching invoice prefix" if lc.get("prior_invoice_prefix_match") else ""
        days_txt = f", {days} days apart" if days is not None else ""
        dup_note = f" | Ledger alert: {prior_cnt} earlier invoice(s) with identical vendor and amount{prefix_txt}{days_txt}"
    return (
        f"Item: {row.get('description', '')} | "
        f"Note: {row.get('memo', '')} | "
        f"Trade: {row.get('csi_division', '')} | "
        f"Amount: ${float(row.get('amount_usd', 0.0)):,.2f}{dup_note}"
    )


def format_ledger_tx_row(row: tuple[Any, ...]) -> str:
    tx_id, csi_div, cost_code, vendor, amount, desc, memo = row
    return (
        f"TX: {tx_id} | Division: {csi_div} | CostCode: {cost_code} | "
        f"Vendor: {vendor} | Amount: ${float(amount or 0.0):,.2f} | "
        f"Description: {desc} | Memo: {memo or ''}"
    )


def compute_multiclass_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    cm: dict[str, dict[str, int]] = {t: {p: 0 for p in labels} for t in labels}
    unknown_preds = 0
    for yt, yp in zip(y_true, y_pred):
        if yt in cm and yp in cm[yt]:
            cm[yt][yp] += 1
        else:
            unknown_preds += 1

    per_class: dict[str, dict[str, Any]] = {}
    total = len(y_true)
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    accuracy = round(correct / total, 4) if total else 0.0

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    weighted_f1_num = 0.0

    for lbl in labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in labels if other != lbl)
        fn = sum(cm[lbl][other] for other in labels if other != lbl)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        weighted_f1_num += f1 * support
        per_class[lbl] = {
            "support": support,
            "pred_count": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    n_lbl = len(labels) or 1
    return {
        "n_rows": total,
        "correct": correct,
        "unknown_preds": unknown_preds,
        "accuracy": accuracy,
        "macro_precision": round(sum(precisions) / n_lbl, 4),
        "macro_recall": round(sum(recalls) / n_lbl, 4),
        "macro_f1": round(sum(f1s) / n_lbl, 4),
        "weighted_f1": round(weighted_f1_num / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def compute_roc_auc(y_true_bin: list[int], scores: list[float]) -> float:
    """Exact rank-based ROC-AUC with average-rank tie handling (stdlib only)."""
    n_pos = sum(y_true_bin)
    n_neg = len(y_true_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    pairs = sorted(zip(scores, y_true_bin), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        pos_in_tie = sum(pairs[k][1] for k in range(i, j + 1))
        rank_sum_pos += pos_in_tie * avg_rank
        i = j + 1
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(auc, 4)


def compute_binary_metrics(
    y_true_bin: list[int],
    probs: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for yt, p in zip(y_true_bin, probs):
        yp = 1 if p >= threshold else 0
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        else:
            tn += 1
    total = len(y_true_bin)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "threshold": threshold,
        "n_rows": total,
        "positives": tp + fn,
        "negatives": tn + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": compute_roc_auc(y_true_bin, probs),
        "confusion_matrix": {
            "actual_positive": {"pred_positive": tp, "pred_negative": fn},
            "actual_negative": {"pred_positive": fp, "pred_negative": tn},
        },
    }


def run_experiment_a1(
    s1_url: str = "http://127.0.0.1:8797",
    batch_size: int = 32,
    throughput_rows: int = 2000,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXPERIMENT A1: Zero-Shot Local CUDA Laya Bulk Classification + Throughput")
    print("=" * 78)

    client = System1Client(backend="laya", base_url=s1_url, timeout_s=120.0, default_batch_size=batch_size)
    # Warm up the pinned CUDA `english` checkpoint so health_before reflects the benchmarked checkpoint
    _ = client.noul_batch(["Concrete slab installation"], "Is this overhead?", batch_size=1)
    client.stats.calls = 0
    client.stats.batch_calls = 0
    client.stats.items_scored = 0
    client.stats.input_tokens = 0
    client.stats.total_latency_ms = 0.0
    health_before = client.health()
    print(f"[A1] Laya health (before): {json.dumps(health_before)}")
    if health_before.get("status") != "ok":
        raise RuntimeError(f"Live CUDA Laya server at {s1_url} is not healthy: {health_before}")

    # Load all 500 strictly held-out test rows
    test_rows: list[dict[str, Any]] = []
    with TEST_TX_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                test_rows.append(json.loads(line))
    assert len(test_rows) == 500, f"Expected 500 rows in {TEST_TX_PATH}, got {len(test_rows)}"

    y_true = [str(r["label"]) for r in test_rows]
    items = [format_laya_test_row(r) for r in test_rows]

    # 1a. Zero-shot 4-class classification via /v1/systemone/batch
    # Note: 4-class choice expands each row into 4 class-criterion pairs in VRAM, so cap at 8 (32 pairs/batch) on 6GB RTX 2060.
    choice_bs = min(8, batch_size)
    print(f"[A1] Running 4-class zero-shot classify_batch on {len(items)} held-out test rows (batch_size={choice_bs})...")
    t0 = time.perf_counter()
    choice_results = client.classify_batch(
        items=items,
        choices=FOUR_CLASS_CRITERIA,
        question=FOUR_CLASS_QUESTION,
        batch_size=choice_bs,
    )
    elapsed_4c = time.perf_counter() - t0
    y_pred_4c = [r.choice for r in choice_results]
    metrics_4c = compute_multiclass_metrics(y_true, y_pred_4c, LAYA_CLASSES)
    metrics_4c["total_latency_sec"] = round(elapsed_4c, 3)
    metrics_4c["rows_per_sec"] = round(len(items) / elapsed_4c, 2) if elapsed_4c > 0 else 0.0
    metrics_4c["ms_per_row"] = round((elapsed_4c * 1000.0) / len(items), 2)
    metrics_4c["batch_size"] = choice_bs
    print(
        f"[A1] 4-class: acc={metrics_4c['accuracy']:.4f}, macro_f1={metrics_4c['macro_f1']:.4f}, "
        f"weighted_f1={metrics_4c['weighted_f1']:.4f}, latency={elapsed_4c:.2f}s ({metrics_4c['rows_per_sec']:.1f} rows/s)"
    )

    # 1b. Zero-shot binary gc_creep Noul detection on ALL 500 held-out test rows
    print(f"[A1] Running binary gc_creep zero-shot noul_batch on {len(items)} held-out test rows (batch_size={batch_size})...")
    y_true_gc = [1 if lbl == "gc_creep" else 0 for lbl in y_true]
    t1 = time.perf_counter()
    noul_results = client.noul_batch(
        items=items,
        statement=GC_CREEP_NOUL_STATEMENT,
        batch_size=batch_size,
    )
    elapsed_gc = time.perf_counter() - t1
    gc_probs = [r.probability for r in noul_results]
    metrics_gc = compute_binary_metrics(y_true_gc, gc_probs, threshold=0.5)
    metrics_gc["total_latency_sec"] = round(elapsed_gc, 3)
    metrics_gc["rows_per_sec"] = round(len(items) / elapsed_gc, 2) if elapsed_gc > 0 else 0.0
    metrics_gc["ms_per_row"] = round((elapsed_gc * 1000.0) / len(items), 2)
    metrics_gc["batch_size"] = batch_size
    metrics_gc["mean_prob_positive"] = round(
        sum(p for y, p in zip(y_true_gc, gc_probs) if y == 1) / max(1, sum(y_true_gc)), 4
    )
    metrics_gc["mean_prob_negative"] = round(
        sum(p for y, p in zip(y_true_gc, gc_probs) if y == 0) / max(1, len(y_true_gc) - sum(y_true_gc)), 4
    )
    # Also compute threshold sensitivity (0.3, 0.5, 0.7) for diagnostic transparency
    metrics_gc["threshold_diagnostics"] = {
        str(th): {
            k: v
            for k, v in compute_binary_metrics(y_true_gc, gc_probs, threshold=th).items()
            if k in ("precision", "recall", "f1", "accuracy", "tp", "fp", "fn", "tn")
        }
        for th in (0.3, 0.5, 0.7)
    }
    print(
        f"[A1] Binary gc_creep Noul (@0.5): P={metrics_gc['precision']:.4f}, R={metrics_gc['recall']:.4f}, "
        f"F1={metrics_gc['f1']:.4f}, Acc={metrics_gc['accuracy']:.4f}, ROC-AUC={metrics_gc['roc_auc']:.4f}, "
        f"latency={elapsed_gc:.2f}s ({metrics_gc['rows_per_sec']:.1f} rows/s)"
    )

    # 2. Raw /v1/systemone/batch throughput benchmark on 2,000 real rows from audit_ledger.sqlite
    db_path = AUDIT_WORKSPACE_SRC / "audit_ledger.sqlite"
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        total_tx_rows = int(conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0])
        raw_rows = conn.execute(
            """
            SELECT tx_id, csi_division, cost_code, vendor_name, amount_usd, description, memo
            FROM transactions
            ORDER BY rowid ASC
            LIMIT ?
            """,
            (throughput_rows,),
        ).fetchall()
    finally:
        conn.close()

    ledger_items = [format_ledger_tx_row(r) for r in raw_rows]
    print(
        f"[A1] Running raw /v1/systemone/batch throughput benchmark on {len(ledger_items)} real "
        f"audit_ledger.sqlite rows (batch_size={batch_size})..."
    )
    t2 = time.perf_counter()
    tp_results = client.noul_batch(
        items=ledger_items,
        statement=GC_CREEP_NOUL_STATEMENT,
        batch_size=batch_size,
    )
    elapsed_tp = time.perf_counter() - t2
    n_tp = len(tp_results)
    rows_per_sec = n_tp / elapsed_tp if elapsed_tp > 0 else 0.0
    ms_per_row = (elapsed_tp * 1000.0) / n_tp if n_tp else 0.0
    n_batches = math.ceil(n_tp / batch_size)
    ms_per_batch = (elapsed_tp * 1000.0) / n_batches if n_batches else 0.0
    extrap_sec_all = total_tx_rows / rows_per_sec if rows_per_sec > 0 else 0.0

    throughput_summary = {
        "source_db": str(db_path),
        "rows_benchmarked": n_tp,
        "total_ledger_transactions": total_tx_rows,
        "batch_size": batch_size,
        "num_batches": n_batches,
        "total_latency_sec": round(elapsed_tp, 3),
        "rows_per_sec": round(rows_per_sec, 2),
        "ms_per_row": round(ms_per_row, 2),
        "ms_per_batch": round(ms_per_batch, 2),
        "extrapolated_51022_rows_sec": round(extrap_sec_all, 2),
        "extrapolated_51022_rows_min": round(extrap_sec_all / 60.0, 2),
        "gt_0_5_flagged_in_2000": sum(1 for r in tp_results if r.probability >= 0.5),
        "gt_0_8_flagged_in_2000": sum(1 for r in tp_results if r.probability >= 0.8),
    }
    print(
        f"[A1] Throughput (2,000 real rows, bs={batch_size}): {throughput_summary['rows_per_sec']:.2f} rows/s "
        f"({throughput_summary['ms_per_row']:.2f} ms/row, {elapsed_tp:.2f}s total) -> "
        f"extrapolated {total_tx_rows:,} rows = {throughput_summary['extrapolated_51022_rows_sec']:.1f}s "
        f"({throughput_summary['extrapolated_51022_rows_min']:.2f} min) on RTX 2060"
    )

    health_after = client.health()
    payload = {
        "experiment": "A1_Construction GMP_ZeroShot_Local_CUDA_Laya",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": s1_url,
        "test_split_path": str(TEST_TX_PATH),
        "health_before": health_before,
        "health_after": health_after,
        "four_class_classification": metrics_4c,
        "binary_gc_creep_noul": metrics_gc,
        "throughput_2000_real_rows": throughput_summary,
        "client_stats": client.stats.to_dict(),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    A1_RESULT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[A1] Saved -> {A1_RESULT_PATH}")
    return payload


# ---------------------------------------------------------------------------
# Experiment A2: End-to-End 4-Arm Local Small LLM Ablation on Construction GMP
# ---------------------------------------------------------------------------


def build_shared_task_prompt() -> str:
    """Exact same task prompt for every arm, built strictly from PROJECT_BRIEF.md."""
    brief = (AUDIT_WORKSPACE_SRC / "PROJECT_BRIEF.md").read_text(encoding="utf-8").strip()
    return (
        f"{brief}\n\n"
        "## Execution Instructions\n"
        "1. Inspect `contract_pages.json` directly to extract the governing contractual rules, thresholds, "
        "markup caps, notice windows, retainage rules, allowance rules, and exact 1-indexed `page_number` citations.\n"
        "2. Audit all four tables in `audit_ledger.sqlite` (`change_orders`, `pay_apps`, `transactions`, `daily_site_logs`) "
        "against the contract rules to detect violations across all eight trap categories: "
        "`markup_overcharge`, `cmar_zero_markup`, `expired_notice`, `retainage_violation`, "
        "`pay_app_math`, `allowance_misalloc`, `duplicate_invoice`, `gc_creep`.\n"
        "3. Save your complete, deduplicated findings to `findings.json` in the workspace using the exact JSON schema above.\n"
        "4. Only after saving `findings.json`, provide a concise final summary (with no tool calls).\n"
    )


SHARED_TOOL_FORMAT_HINT = (
    "Tool-call format: to invoke a tool, emit a single valid JSON object inside "
    "<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {...}}</tool_call>. "
    "Use exact argument names from the tool schema. Do not emit tool calls once `findings.json` is written and you are giving your final summary."
)


def prepare_isolated_workspace(run_dir: Path) -> Path:
    ws = run_dir / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    for fname in ("PROJECT_BRIEF.md", "contract_pages.json", "audit_ledger.sqlite"):
        shutil.copy2(AUDIT_WORKSPACE_SRC / fname, ws / fname)
    return ws


def extract_findings_from_text(text: str) -> list[dict[str, Any]] | None:
    if not text:
        return None
    # Try fenced json blocks first
    for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and isinstance(obj.get("findings"), list):
                return [x for x in obj["findings"] if isinstance(x, dict)]
            if isinstance(obj, list) and all(isinstance(x, dict) for x in obj):
                if any("record_id" in x or "trap_type" in x for x in obj):
                    return obj
        except Exception:
            continue
    # Try raw JSON object containing "findings"
    idx = text.find('{"findings"')
    if idx == -1:
        idx = text.find("{")
    if idx != -1:
        dec = json.JSONDecoder()
        try:
            obj, _ = dec.raw_decode(text, idx)
            if isinstance(obj, dict) and isinstance(obj.get("findings"), list):
                return [x for x in obj["findings"] if isinstance(x, dict)]
        except Exception:
            pass
    return None


def locate_and_load_findings(
    ws: Path,
    scratch_dir: Path,
    final_answer: str,
) -> tuple[list[dict[str, Any]], str, str | None]:
    for cand in (ws / "findings.json", scratch_dir / "findings.json"):
        if cand.exists() and cand.stat().st_size > 0:
            try:
                preds = load_predictions(cand)
                return preds, "workspace_file" if cand.parent == ws else "scratch_file", str(cand)
            except Exception as exc:
                return [], f"invalid_json_file:{type(exc).__name__}", str(cand)

    # Also check if agent wrote a similarly named json file in workspace (e.g., audit_findings.json)
    for cand in sorted(ws.glob("*finding*.json")):
        if cand.name == "contract_pages.json":
            continue
        try:
            preds = load_predictions(cand)
            return preds, f"workspace_alt_file:{cand.name}", str(cand)
        except Exception:
            continue

    extracted = extract_findings_from_text(final_answer)
    if extracted is not None:
        fallback_path = ws / "findings_extracted_from_final_answer.json"
        fallback_path.write_text(json.dumps({"findings": extracted}, indent=2, ensure_ascii=False), encoding="utf-8")
        return extracted, "final_answer_json", str(fallback_path)

    return [], "missing", None


def inspect_receipts_summary(receipts_db_path: Path, run_id: str) -> dict[str, Any]:
    ledger = ReceiptLedger(receipts_db_path)
    try:
        rows = ledger.get_receipts(run_id)
    finally:
        ledger.close()
    event_counts: dict[str, int] = {}
    tool_counts: dict[str, int] = {}
    s1_cli_or_helper_bash_calls = 0
    for r in rows:
        ev = str(r.get("event_type") or "")
        event_counts[ev] = event_counts.get(ev, 0) + 1
        tn = r.get("tool_name")
        if tn and ev != "llm_call":
            tool_counts[str(tn)] = tool_counts.get(str(tn), 0) + 1
        if ev == "bash_exec":
            cmd = str(r.get("command_or_args") or "")
            if "s1_cli" in cmd or "s1_helper" in cmd or "8797" in cmd:
                s1_cli_or_helper_bash_calls += 1
    return {
        "total_receipt_rows": len(rows),
        "event_counts": event_counts,
        "tool_counts": tool_counts,
        "s1_cli_or_helper_bash_calls": s1_cli_or_helper_bash_calls,
    }


def run_single_arm(
    arm: str,
    model: str,
    task_prompt: str,
    truth_data: dict[str, Any],
    ollama_base_url: str,
    s1_url: str,
    max_turns: int,
    llm_timeout_s: float,
    cmd_timeout_s: float,
) -> dict[str, Any]:
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model)
    run_tag = f"{arm}__{safe_model}"
    run_dir = RUNS_DIR / run_tag
    state_dir = run_dir / "state"
    if state_dir.exists():
        shutil.rmtree(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    ws = prepare_isolated_workspace(run_dir)
    receipts_db = state_dir / "receipts.db"

    print("\n" + "-" * 78)
    print(f"[A2] Starting arm={arm} | model={model} | max_turns={max_turns} | ws={ws}")
    print("-" * 78, flush=True)

    llm = OpenAICompatibleClient(
        model=model,
        base_url=ollama_base_url,
        api_key="ollama",
        timeout_s=llm_timeout_s,
        temperature=0.0,
        max_tokens=1024,
        allow_bash_fence_fallback=(arm != ARM_0_FLAT_BASELINE),
    )

    cfg = HarnessConfig(
        arm=arm,
        workspace_dir=ws,
        workspace_rw=True,
        state_dir=state_dir,
        receipts_db_path=receipts_db,
        contract_pages_json=ws / "contract_pages.json",
        max_turns=max_turns,
        sliding_window_turns=6,
        branch_factor=4,
        max_inline_chars=2400,
        command_timeout_s=cmd_timeout_s,
        use_bwrap=True,
        s1_url=s1_url,
        s1_backend="laya",
        safety_threshold=0.72,
        loop_threshold=0.78,
        enable_s1_prompt_hint=True,
        system_prompt_extra=SHARED_TOOL_FORMAT_HINT,
    )

    agent = HarnessAgent(cfg, llm_client=llm)
    t0 = time.perf_counter()
    error_msg: str | None = None
    run_res = None
    try:
        run_res = agent.run(
            task_prompt=task_prompt,
            task_id="construction_gmp_full_audit_v1",
            run_id=f"construction_gmp_{run_tag}",
        )
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        print(f"[A2] ERROR in {run_tag}: {error_msg}", flush=True)
    finally:
        agent.close()
    wall_clock_sec = round(time.perf_counter() - t0, 2)

    final_answer = run_res.final_answer if run_res else ""
    preds, findings_source, findings_path = locate_and_load_findings(
        ws=ws,
        scratch_dir=state_dir / "scratch",
        final_answer=final_answer,
    )
    grade = grade_predictions(preds, truth_data)

    llm_stats = run_res.llm_stats if run_res else llm.stats.to_dict()
    s1_stats = run_res.system1_stats if run_res else {}
    mem_stats = run_res.memory_stats if run_res else {}
    receipts_summary = (
        inspect_receipts_summary(receipts_db, run_res.run_id)
        if (run_res and receipts_db.exists())
        else {}
    )

    total_prompt = int(llm_stats.get("prompt_tokens", 0))
    cached_tokens = int(llm_stats.get("cached_prompt_tokens", 0))
    kv_prefix_hit_pct = round(float(llm_stats.get("mean_prefix_match_ratio", 0.0)) * 100.0, 2)
    real_cache_hit_pct = round((cached_tokens / total_prompt) * 100.0, 2) if total_prompt > 0 else 0.0

    m = grade["metrics"]
    c = grade["counts"]
    record: dict[str, Any] = {
        "arm": arm,
        "model": model,
        "run_id": run_res.run_id if run_res else f"construction_gmp_{run_tag}",
        "status": run_res.status if run_res else "error",
        "error": error_msg,
        "findings_source": findings_source,
        "findings_path": findings_path,
        "receipts_db_path": str(receipts_db),
        "workspace_path": str(ws),
        # Grader headline metrics
        "dollar_recovery_pct": m["dollar_recovery_pct"],
        "credited_recovery_pct": m["credited_recovery_pct"],
        "exact_matched_overcharge_usd": m["exact_matched_overcharge_usd"],
        "total_planted_overcharge_usd": m["total_planted_overcharge_usd"],
        "total_usd_error": m["total_usd_error"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "citation_accuracy_pct": m["citation_accuracy_pct"],
        "false_positive_rate": m["false_positive_rate"],
        "tp": c["tp"],
        "fp": c["fp"],
        "fn": c["fn"],
        "total_pred": c["total_pred"],
        "total_truth": c["total_truth"],
        # Harness & KV / System 1 telemetry
        "turns_used": run_res.turns if run_res else 0,
        "max_turns": max_turns,
        "peak_context_tokens": int(llm_stats.get("peak_context_tokens", 0)),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": int(llm_stats.get("completion_tokens", 0)),
        "kv_prefix_hit_pct": kv_prefix_hit_pct,
        "real_ollama_cached_tokens": cached_tokens,
        "real_ollama_cache_hit_pct": real_cache_hit_pct,
        "wall_clock_sec": wall_clock_sec,
        "laya_calls": int(s1_stats.get("calls", 0)),
        "laya_items_scored": int(s1_stats.get("items_scored", 0)),
        "safety_blocks": int(run_res.blocked_commands if run_res else 0),
        "loop_triggers": int(run_res.loop_nudges if run_res else 0),
        "cost_usd": 0.0,
        # Detailed breakdowns
        "per_trap_type": grade["per_trap_type"],
        "llm_stats": llm_stats,
        "system1_stats": s1_stats,
        "memory_stats": mem_stats,
        "receipts_summary": receipts_summary,
        "final_answer_preview": final_answer[:600],
    }

    print(
        f"[A2] DONE {run_tag}: status={record['status']} turns={record['turns_used']}/{max_turns} "
        f"findings={record['total_pred']} ({findings_source}) | "
        f"TP={record['tp']} FP={record['fp']} FN={record['fn']} | "
        f"$Rec={record['dollar_recovery_pct']:.2f}% P={record['precision']:.3f} R={record['recall']:.3f} "
        f"F1={record['f1']:.3f} Cite={record['citation_accuracy_pct']:.1f}% | "
        f"peakCtx={record['peak_context_tokens']} KV={record['kv_prefix_hit_pct']:.1f}% "
        f"realCached={record['real_ollama_cached_tokens']} ({record['real_ollama_cache_hit_pct']:.1f}%) "
        f"wall={wall_clock_sec:.1f}s laya={record['laya_calls']} blocks={record['safety_blocks']} loops={record['loop_triggers']}",
        flush=True,
    )
    return record


def format_a2_markdown_table(runs: list[dict[str, Any]]) -> str:
    header = (
        "| Arm | Model | Turns | Pred (TP/FP) | $Rec% | Prec | Rec | F1 | Cite% | FPR | "
        "Peak Ctx | Prompt Tok | KV Prefix% | Ollama Cached | Laya Calls | Loops/Blocks | Wall(s) | Cost |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in runs:
        lines.append(
            f"| `{r['arm']}` | `{r['model']}` | {r['turns_used']}/{r['max_turns']} | "
            f"{r['total_pred']} ({r['tp']}/{r['fp']}) | {r['dollar_recovery_pct']:.2f}% | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | "
            f"{r['citation_accuracy_pct']:.1f}% | {r['false_positive_rate']:.6f} | "
            f"{r['peak_context_tokens']:,} | {r['total_prompt_tokens']:,} | "
            f"{r['kv_prefix_hit_pct']:.1f}% | {r['real_ollama_cached_tokens']:,} ({r['real_ollama_cache_hit_pct']:.1f}%) | "
            f"{r['laya_calls']} | {r['loop_triggers']}/{r['safety_blocks']} | "
            f"{r['wall_clock_sec']:.1f}s | $0.00 |"
        )
    return "\n".join(lines)


def run_experiment_a2(
    model: str = "qwen2.5-coder:3b",
    include_7b_arm3: bool = True,
    ollama_base_url: str = "http://127.0.0.1:11434/v1",
    s1_url: str = "http://127.0.0.1:8797",
    max_turns: int = 16,
    llm_timeout_s: float = 120.0,
    cmd_timeout_s: float = 45.0,
    arms: list[str] | None = None,
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXPERIMENT A2: End-to-End 4-Arm Local Small LLM Ablation on Construction GMP")
    print("=" * 78)

    truth_data = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    task_prompt = build_shared_task_prompt()

    selected_arms = arms or [
        ARM_0_FLAT_BASELINE,
        ARM_1_BASH_ONLY,
        ARM_2_BASH_TREE_MEMORY,
        ARM_3_FULL_TRIO,
    ]

    schedule: list[tuple[str, str]] = [(arm, model) for arm in selected_arms]
    if include_7b_arm3 and model != "qwen2.5-coder:7b":
        schedule.append((ARM_3_FULL_TRIO, "qwen2.5-coder:7b"))

    results_runs: list[dict[str, Any]] = []
    for arm, mdl in schedule:
        rec = run_single_arm(
            arm=arm,
            model=mdl,
            task_prompt=task_prompt,
            truth_data=truth_data,
            ollama_base_url=ollama_base_url,
            s1_url=s1_url,
            max_turns=max_turns,
            llm_timeout_s=llm_timeout_s,
            cmd_timeout_s=cmd_timeout_s,
        )
        results_runs.append(rec)

        # Persist incrementally after every arm so partial progress is never lost
        payload = {
            "experiment": "A2_Construction GMP_4Arm_Local_LLM_Ablation",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "ollama_base_url": ollama_base_url,
            "s1_url": s1_url,
            "ground_truth_path": str(GROUND_TRUTH_PATH),
            "workspace_source": str(AUDIT_WORKSPACE_SRC),
            "max_turns": max_turns,
            "runs": results_runs,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        A2_RESULT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print("EXPERIMENT A2 SUMMARY TABLE")
    print("=" * 78)
    print(format_a2_markdown_table(results_runs))
    print(f"\n[A2] Saved -> {A2_RESULT_PATH}")
    return payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Lane A (Construction GMP) 4-arm ablation + Laya zero-shot benchmark")
    parser.add_argument("--only", choices=("all", "a1", "a2"), default="all")
    parser.add_argument("--model", default="qwen2.5-coder:3b")
    parser.add_argument("--no-7b", action="store_true", help="Skip extra Arm 3 run on qwen2.5-coder:7b")
    parser.add_argument("--arms", default=None, help="Comma-separated subset of arms for A2")
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--throughput-rows", type=int, default=2000)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--s1-url", default="http://127.0.0.1:8797")
    parser.add_argument("--llm-timeout", type=float, default=120.0)
    parser.add_argument("--cmd-timeout", type=float, default=45.0)
    args = parser.parse_args()

    if args.only in ("all", "a1"):
        run_experiment_a1(
            s1_url=args.s1_url,
            batch_size=args.batch_size,
            throughput_rows=args.throughput_rows,
        )

    if args.only in ("all", "a2"):
        arms_list = [a.strip() for a in args.arms.split(",") if a.strip()] if args.arms else None
        run_experiment_a2(
            model=args.model,
            include_7b_arm3=not args.no_7b,
            ollama_base_url=args.ollama_url,
            s1_url=args.s1_url,
            max_turns=args.max_turns,
            llm_timeout_s=args.llm_timeout,
            cmd_timeout_s=args.cmd_timeout,
            arms=arms_list,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
