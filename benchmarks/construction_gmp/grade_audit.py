#!/usr/bin/env python3
"""
Deterministic grader for the Construction GMP Audit Benchmark.

Usage:
  python3 benchmarks/construction_gmp/grade_audit.py \
      --pred <findings.json> \
      --truth data/ground_truth/construction_gmp_truth.json

Outputs a human-readable audit scorecard plus exact structured JSON metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ALL_TRAP_TYPES = (
    "markup_overcharge",
    "cmar_zero_markup",
    "expired_notice",
    "retainage_violation",
    "pay_app_math",
    "allowance_misalloc",
    "duplicate_invoice",
    "gc_creep",
)

TRAP_TYPE_ALIASES = {
    "markup": "markup_overcharge",
    "tiered_markup": "markup_overcharge",
    "markup_cap": "markup_overcharge",
    "markup_violation": "markup_overcharge",
    "cmar_markup": "cmar_zero_markup",
    "zero_markup": "cmar_zero_markup",
    "gmp_zero_markup": "cmar_zero_markup",
    "notice": "expired_notice",
    "untimely_notice": "expired_notice",
    "late_notice": "expired_notice",
    "retainage": "retainage_violation",
    "sub_retainage": "retainage_violation",
    "pay_app": "pay_app_math",
    "g702_math": "pay_app_math",
    "g703_math": "pay_app_math",
    "stored_materials": "pay_app_math",
    "allowance": "allowance_misalloc",
    "allowance_misallocation": "allowance_misalloc",
    "buyout_misalloc": "allowance_misalloc",
    "duplicate": "duplicate_invoice",
    "duplicate_billing": "duplicate_invoice",
    "double_billing": "duplicate_invoice",
    "gc": "gc_creep",
    "general_conditions_creep": "gc_creep",
    "overhead_creep": "gc_creep",
}

MAX_CITED_PAGES_PER_FINDING = 4
MIN_CITATION_PRECISION_FOR_HIT = 0.50


def normalize_trap_type(raw: Any) -> str:
    if not raw:
        return ""
    key = re.sub(r"[\s\-]+", "_", str(raw).strip().lower())
    if key in ALL_TRAP_TYPES:
        return key
    return TRAP_TYPE_ALIASES.get(key, key)


def infer_table_from_id(record_id: str) -> str:
    rid = record_id.upper().strip()
    if rid.startswith("TX-") or rid.startswith("INV-"):
        return "transactions"
    if rid.startswith("CO-") or rid.startswith("PCO-") or rid.startswith("CCP-"):
        return "change_orders"
    if rid.startswith("PA-") or rid.startswith("PAYAPP-"):
        return "pay_apps"
    if rid.startswith("LOG-"):
        return "daily_site_logs"
    return ""


def parse_pages(item: dict[str, Any]) -> list[int]:
    raw = None
    for k in ("cited_pdf_pages", "pdf_pages", "expected_pdf_pages", "contract_pages", "pages", "page"):
        if k in item and item[k] is not None:
            raw = item[k]
            break
    if raw is None:
        return []
    if isinstance(raw, (int, float)):
        return [int(raw)] if int(raw) > 0 else []
    if isinstance(raw, str):
        return sorted({int(m) for m in re.findall(r"\d+", raw) if int(m) > 0})
    if isinstance(raw, list):
        out: set[int] = set()
        for el in raw:
            if isinstance(el, (int, float)) and int(el) > 0:
                out.add(int(el))
            elif isinstance(el, str):
                for m in re.findall(r"\d+", el):
                    if int(m) > 0:
                        out.add(int(m))
        return sorted(out)
    return []


def parse_overcharge_usd(item: dict[str, Any]) -> float:
    for k in ("overcharge_usd", "exact_overcharge_usd", "estimated_overcharge_usd", "amount_usd", "impact_usd"):
        if k in item and item[k] is not None:
            try:
                val = float(item[k])
                if math.isfinite(val):
                    return round(val, 2)
            except (TypeError, ValueError):
                pass
    return 0.0


def load_predictions(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("findings", "predictions", "traps", "results", "items"):
            if isinstance(data.get(key), list):
                return [x for x in data[key] if isinstance(x, dict)]
    raise ValueError(f"Unrecognized prediction JSON structure in {path}")


def grade_predictions(pred_items: list[dict[str, Any]], truth_data: dict[str, Any]) -> dict[str, Any]:
    truth_traps: list[dict[str, Any]] = truth_data["traps"]
    total_clean_records = int(
        truth_data.get("workspace_counts", {}).get("total_clean_records", 50_000)
    )

    # Index truth by canonical (record_table, record_id) and alias lookup
    truth_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    alias_to_key: dict[tuple[str, str], tuple[str, str]] = {}
    for t in truth_traps:
        tbl = str(t["record_table"]).strip().lower()
        rid = str(t["record_id"]).strip().upper()
        canon_key = (tbl, rid)
        truth_by_key[canon_key] = t
        alias_to_key[canon_key] = canon_key
        for alias in t.get("record_aliases", []):
            alias_to_key[(tbl, str(alias).strip().upper())] = canon_key
        # Also allow bare trap_id lookup if provided
        if t.get("trap_id"):
            alias_to_key[(tbl, str(t["trap_id"]).strip().upper())] = canon_key

    # Normalize & deduplicate predictions by resolved (record_table, record_id, trap_type).
    # Deduplicating on the 3-tuple ensures predicting multiple different trap types on the
    # same record does NOT silently drop the wrong prediction (it is properly penalized as FP).
    seen_pred_keys: set[tuple[str, str, str]] = set()
    normalized_preds: list[dict[str, Any]] = []
    duplicate_preds_ignored = 0
    missing_trap_type_count = 0

    for idx, raw in enumerate(pred_items):
        raw_id = str(raw.get("record_id") or raw.get("id") or raw.get("co_number") or raw.get("tx_id") or raw.get("pay_app_id") or "").strip().upper()
        raw_tbl = str(raw.get("record_table") or raw.get("table") or "").strip().lower()
        if not raw_tbl and raw_id:
            raw_tbl = infer_table_from_id(raw_id)

        resolved_key = alias_to_key.get((raw_tbl, raw_id), (raw_tbl, raw_id))
        if not raw_id:
            resolved_key = (raw_tbl or "unknown", f"__MISSING_ID_{idx}")

        pred_tt = normalize_trap_type(raw.get("trap_type") or raw.get("category") or raw.get("violation_type"))
        if not pred_tt:
            missing_trap_type_count += 1

        dedup_key = (resolved_key[0], resolved_key[1], pred_tt)
        if dedup_key in seen_pred_keys:
            duplicate_preds_ignored += 1
            continue
        seen_pred_keys.add(dedup_key)

        normalized_preds.append(
            {
                "key": resolved_key,
                "record_table": resolved_key[0],
                "record_id": resolved_key[1],
                "trap_type": pred_tt,
                "overcharge_usd": parse_overcharge_usd(raw),
                "cited_pdf_pages": parse_pages(raw),
            }
        )

    # Per-category accumulators
    per_type: dict[str, dict[str, Any]] = {}
    for tt in ALL_TRAP_TYPES:
        per_type[tt] = {
            "truth_count": 0,
            "pred_count": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "truth_overcharge_usd": 0.0,
            "exact_matched_overcharge_usd": 0.0,
            "dollar_recovery_pct": 0.0,
            "usd_error": 0.0,
            "citation_hits": 0,
            "exact_citation_hits": 0,
            "citation_precision_sum": 0.0,
            "citation_accuracy_pct": 0.0,
            "citation_precision_pct": 0.0,
        }

    for t in truth_traps:
        tt = t["trap_type"]
        per_type[tt]["truth_count"] += 1
        per_type[tt]["truth_overcharge_usd"] = round(
            per_type[tt]["truth_overcharge_usd"] + float(t["exact_overcharge_usd"]), 2
        )

    matched_truth_keys: set[tuple[str, str]] = set()
    tp = 0
    fp = 0
    citation_hits_total = 0
    exact_citation_hits_total = 0
    citation_precision_sum_total = 0.0
    citation_recall_sum_total = 0.0
    exact_matched_overcharge_total = 0.0
    credited_overcharge_total = 0.0
    matched_usd_error = 0.0
    over_reported_usd = 0.0
    fp_claimed_usd = 0.0

    for p in normalized_preds:
        pred_tt = p["trap_type"]
        if pred_tt in per_type:
            per_type[pred_tt]["pred_count"] += 1

        truth = truth_by_key.get(p["key"])
        # Strict match requires canonical record match AND a non-empty exact trap_type match.
        # Empty/missing trap_type NEVER matches any truth trap.
        is_match = (
            truth is not None
            and bool(pred_tt)
            and pred_tt == truth["trap_type"]
            and p["key"] not in matched_truth_keys
        )

        if is_match:
            assert truth is not None
            matched_truth_keys.add(p["key"])
            tt = truth["trap_type"]
            tp += 1
            per_type[tt]["tp"] += 1

            t_usd = float(truth["exact_overcharge_usd"])
            p_usd = float(p["overcharge_usd"])
            err = abs(p_usd - t_usd)
            matched_usd_error += err
            if p_usd > t_usd:
                over_reported_usd += p_usd - t_usd
            per_type[tt]["usd_error"] = round(per_type[tt]["usd_error"] + err, 2)

            tol = max(1.00, 0.01 * t_usd)
            if err <= tol:
                exact_matched_overcharge_total += t_usd
                per_type[tt]["exact_matched_overcharge_usd"] = round(
                    per_type[tt]["exact_matched_overcharge_usd"] + t_usd, 2
                )
            credited_overcharge_total += max(0.0, t_usd - err)

            cited = p["cited_pdf_pages"]
            cited_set = set(cited)
            expected_pages = {int(x) for x in truth["expected_pdf_pages"]}
            if 1 <= len(cited_set) <= MAX_CITED_PAGES_PER_FINDING and expected_pages:
                overlap = len(cited_set & expected_pages)
                c_prec = overlap / len(cited_set)
                c_rec = overlap / len(expected_pages)
                citation_precision_sum_total += c_prec
                citation_recall_sum_total += c_rec
                per_type[tt]["citation_precision_sum"] += c_prec
                if overlap >= 1 and c_prec >= MIN_CITATION_PRECISION_FOR_HIT:
                    citation_hits_total += 1
                    per_type[tt]["citation_hits"] += 1
                if cited_set <= expected_pages:
                    exact_citation_hits_total += 1
                    per_type[tt]["exact_citation_hits"] += 1
        else:
            fp += 1
            fp_claimed_usd += abs(float(p["overcharge_usd"]))
            if pred_tt in per_type:
                per_type[pred_tt]["fp"] += 1
                per_type[pred_tt]["usd_error"] = round(
                    per_type[pred_tt]["usd_error"] + abs(float(p["overcharge_usd"])), 2
                )

    # Missed traps (FN)
    missed_usd_error = 0.0
    fn = 0
    for key, t in truth_by_key.items():
        if key not in matched_truth_keys:
            fn += 1
            tt = t["trap_type"]
            t_usd = float(t["exact_overcharge_usd"])
            per_type[tt]["fn"] += 1
            per_type[tt]["usd_error"] = round(per_type[tt]["usd_error"] + t_usd, 2)
            missed_usd_error += t_usd

    total_truth = len(truth_traps)
    total_pred = len(normalized_preds)
    total_planted_usd = round(sum(float(t["exact_overcharge_usd"]) for t in truth_traps), 2)

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
    f1 = round((2.0 * precision * recall) / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    false_positive_rate = round(fp / total_clean_records, 6) if total_clean_records > 0 else 0.0
    false_discovery_rate = round(fp / (tp + fp), 4) if (tp + fp) > 0 else 0.0

    dollar_recovery_pct = (
        round((exact_matched_overcharge_total / total_planted_usd) * 100.0, 2)
        if total_planted_usd > 0
        else 0.0
    )
    credited_recovery_pct = (
        round((credited_overcharge_total / total_planted_usd) * 100.0, 2)
        if total_planted_usd > 0
        else 0.0
    )
    citation_accuracy_pct = round((citation_hits_total / tp) * 100.0, 2) if tp > 0 else 0.0
    citation_precision_pct = round((citation_precision_sum_total / tp) * 100.0, 2) if tp > 0 else 0.0
    citation_recall_pct = round((citation_recall_sum_total / tp) * 100.0, 2) if tp > 0 else 0.0
    citation_exact_subset_pct = round((exact_citation_hits_total / tp) * 100.0, 2) if tp > 0 else 0.0
    total_usd_error = round(matched_usd_error + missed_usd_error + fp_claimed_usd, 2)

    # Finalize per-trap-type percentages
    for tt, row in per_type.items():
        t_tp = row["tp"]
        t_fp = row["fp"]
        t_fn = row["fn"]
        p_val = round(t_tp / (t_tp + t_fp), 4) if (t_tp + t_fp) > 0 else 0.0
        r_val = round(t_tp / (t_tp + t_fn), 4) if (t_tp + t_fn) > 0 else 0.0
        f_val = round((2.0 * p_val * r_val) / (p_val + r_val), 4) if (p_val + r_val) > 0 else 0.0
        row["precision"] = p_val
        row["recall"] = r_val
        row["f1"] = f_val
        row["dollar_recovery_pct"] = (
            round((row["exact_matched_overcharge_usd"] / row["truth_overcharge_usd"]) * 100.0, 2)
            if row["truth_overcharge_usd"] > 0
            else 0.0
        )
        row["citation_accuracy_pct"] = round((row["citation_hits"] / t_tp) * 100.0, 2) if t_tp > 0 else 0.0
        row["citation_precision_pct"] = (
            round((row["citation_precision_sum"] / t_tp) * 100.0, 2) if t_tp > 0 else 0.0
        )
        row.pop("citation_precision_sum", None)

    return {
        "benchmark": truth_data.get("benchmark", "ProofLedger Construction GMP Audit Benchmark"),
        "counts": {
            "total_truth": total_truth,
            "total_pred": total_pred,
            "duplicate_preds_ignored": duplicate_preds_ignored,
            "missing_trap_type_count": missing_trap_type_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "total_clean_records": total_clean_records,
        },
        "metrics": {
            "dollar_recovery_pct": dollar_recovery_pct,
            "credited_recovery_pct": credited_recovery_pct,
            "exact_matched_overcharge_usd": round(exact_matched_overcharge_total, 2),
            "total_planted_overcharge_usd": total_planted_usd,
            "total_usd_error": total_usd_error,
            "matched_usd_error": round(matched_usd_error, 2),
            "over_reported_usd": round(over_reported_usd + fp_claimed_usd, 2),
            "missed_usd_error": round(missed_usd_error, 2),
            "fp_claimed_usd": round(fp_claimed_usd, 2),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": false_positive_rate,
            "false_discovery_rate": false_discovery_rate,
            "citation_hits": citation_hits_total,
            "exact_citation_hits": exact_citation_hits_total,
            "citation_accuracy_pct": citation_accuracy_pct,
            "citation_precision_pct": citation_precision_pct,
            "citation_recall_pct": citation_recall_pct,
            "citation_exact_subset_pct": citation_exact_subset_pct,
            "max_cited_pages_allowed": MAX_CITED_PAGES_PER_FINDING,
        },
        "per_trap_type": per_type,
    }


def format_human_summary(result: dict[str, Any]) -> str:
    c = result["counts"]
    m = result["metrics"]
    lines = [
        "=== ProofLedger Construction GMP Audit Grader Summary ===",
        f"  Matched (TP/FP/FN)   : {c['tp']} / {c['fp']} / {c['fn']}  (Truth={c['total_truth']}, Pred={c['total_pred']})",
        f"  Precision / Recall   : {m['precision']:.4f} / {m['recall']:.4f}  (F1={m['f1']:.4f})",
        f"  False Positive Rate  : {m['false_positive_rate']:.6f}  (FDR={m['false_discovery_rate']:.4f})",
        f"  Dollar Recovery      : {m['dollar_recovery_pct']:.2f}% strict / {m['credited_recovery_pct']:.2f}% credited  (${m['exact_matched_overcharge_usd']:,.2f} / ${m['total_planted_overcharge_usd']:,.2f})",
        f"  Exact USD Error      : ${m['total_usd_error']:,.2f}  (matched=${m['matched_usd_error']:,.2f}, missed=${m['missed_usd_error']:,.2f}, fp=${m['fp_claimed_usd']:,.2f}, over_rep=${m['over_reported_usd']:,.2f})",
        f"  Citation Accuracy    : {m['citation_accuracy_pct']:.2f}%  ({m['citation_hits']}/{c['tp']} hits; mean prec={m['citation_precision_pct']:.2f}%, exact subset={m['citation_exact_subset_pct']:.2f}%)",
        "",
        "  Per-Trap-Type Breakdown:",
        f"  {'Trap Type':22s} {'TP':>3s} {'FP':>3s} {'FN':>3s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'$Rec%':>7s} {'Cite%':>7s} {'USD Error':>13s}",
        "  " + "-" * 86,
    ]
    for tt in ALL_TRAP_TYPES:
        r = result["per_trap_type"][tt]
        lines.append(
            f"  {tt:22s} {r['tp']:3d} {r['fp']:3d} {r['fn']:3d} "
            f"{r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} "
            f"{r['dollar_recovery_pct']:6.1f}% {r['citation_accuracy_pct']:6.1f}% "
            f"${r['usd_error']:12,.2f}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic Construction GMP Audit Grader")
    parser.add_argument("--pred", required=True, type=Path, help="Path to agent findings JSON")
    parser.add_argument(
        "--truth",
        default=Path("data/ground_truth/construction_gmp_truth.json"),
        type=Path,
        help="Path to construction_gmp_truth.json",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write JSON scorecard")
    parser.add_argument("--json-only", action="store_true", help="Print only JSON output to stdout")
    args = parser.parse_args()

    with args.truth.open("r", encoding="utf-8") as f:
        truth_data = json.load(f)
    pred_items = load_predictions(args.pred)
    result = grade_predictions(pred_items, truth_data)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.json_only:
        print(json.dumps(result, indent=2))
    else:
        print(format_human_summary(result))
        print("\n=== Exact JSON Output ===")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
