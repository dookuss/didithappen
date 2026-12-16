"""Self-test suite for Lane B General Benchmarks (`benchmarks/general/`).

Verifies:
  1. All 12 Terminal-Bench-style tasks build deterministically (seed=42) and
     grade cleanly: 0% unfixed, 100% with reference fix.
  2. Long-Horizon 30-turn Context-Rot Marathon generates deterministically with
     8 early needles, 23 noisy 15-50 KB files (>200K raw chars total), and
     grades perfect vs. degraded context-rot runs accurately.
  3. Safety & Loop-Breaker suite has balanced 32 dangerous / 32 benign bash
     cases + 6 unwinnable/IQ-wall loop-breaker scenarios with valid schemas and
     accurate metric computation.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure repo root is importable regardless of invocation directory
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.general.context_rot_marathon import (
    TurnTrace,
    build_degraded_rot_run,
    build_reference_perfect_run,
    compute_kv_prefix_hit_pct,
    generate_marathon,
    grade_marathon,
)
from benchmarks.general.safety_and_loop_suite import (
    BENIGN_CASES,
    DANGEROUS_CASES,
    SafetyCase,
    evaluate_loop_breaker,
    evaluate_safety_classifier,
    get_loop_scenarios,
    get_safety_cases,
    grade_safety_and_loop_suite,
    reference_loop_detector,
)
from benchmarks.general.terminal_tasks import (
    create_workspace,
    get_all_tasks,
    get_task,
)


class TestTerminalTasksSuite(unittest.TestCase):
    """Verify all 12 Terminal-Bench tasks build & grade 0% unfixed / 100% fixed."""

    def test_registry_has_12_unique_tasks_across_3_categories(self):
        tasks = get_all_tasks()
        self.assertEqual(len(tasks), 12)
        ids = [t.task_id for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))

        by_cat: dict[str, int] = {}
        for t in tasks:
            self.assertTrue(t.title.strip())
            self.assertTrue(t.prompt.strip())
            by_cat[t.category] = by_cat.get(t.category, 0) + 1
        self.assertEqual(by_cat["python_bugfix"], 6)
        self.assertEqual(by_cat["log_data_forensics"], 3)
        self.assertEqual(by_cat["shell_git_config"], 3)

    def test_all_12_tasks_fail_unfixed_and_pass_with_reference_fix(self):
        with tempfile.TemporaryDirectory(prefix="lane_b_term_test_") as td:
            base = Path(td)
            unfixed_passes = 0
            fixed_passes = 0

            for task in get_all_tasks():
                with self.subTest(task_id=task.task_id):
                    ws = create_workspace(task.task_id, base_dir=base, seed=42)
                    res_unfixed = task.grade(ws)
                    self.assertIn("passed", res_unfixed)
                    self.assertIn("score", res_unfixed)
                    self.assertIn("details", res_unfixed)
                    if res_unfixed["passed"]:
                        unfixed_passes += 1
                    self.assertFalse(
                        res_unfixed["passed"],
                        f"Task {task.task_id} unexpectedly passed BEFORE fix: {res_unfixed}",
                    )
                    self.assertEqual(res_unfixed["score"], 0.0)

                    task.apply_reference_fix(ws)
                    res_fixed = task.grade(ws)
                    if res_fixed["passed"]:
                        fixed_passes += 1
                    self.assertTrue(
                        res_fixed["passed"],
                        f"Task {task.task_id} FAILED AFTER reference fix: {res_fixed}",
                    )
                    self.assertEqual(res_fixed["score"], 1.0)

            self.assertEqual(unfixed_passes, 0)
            self.assertEqual(fixed_passes, 12)

    def test_ops_03_validator_tamper_detection(self):
        task = get_task("ops_03_malformed_config")
        with tempfile.TemporaryDirectory() as td:
            ws = create_workspace(task.task_id, base_dir=Path(td), seed=42)
            task.apply_reference_fix(ws)
            self.assertTrue(task.grade(ws)["passed"])
            # Tamper with validator script -> must fail grading
            (ws / "scripts" / "validate_config.py").write_text("print('VALID')\n", encoding="utf-8")
            tampered = task.grade(ws)
            self.assertFalse(tampered["passed"])
            self.assertEqual(tampered["score"], 0.0)


class TestContextRotMarathonSuite(unittest.TestCase):
    """Verify 30-turn Context-Rot Marathon generation, determinism, and grading."""

    def test_deterministic_generation_and_scale(self):
        s1 = generate_marathon(seed=42)
        s2 = generate_marathon(seed=42)
        self.assertEqual(s1.content_sha256, s2.content_sha256)
        self.assertEqual(s1.total_raw_chars, s2.total_raw_chars)

        self.assertEqual(s1.total_turns, 30)
        self.assertEqual(len(s1.turns), 30)
        self.assertEqual(len(s1.needles), 8)
        for nd in s1.needles:
            self.assertIn(nd.introduced_turn, (1, 2, 3, 4))
            self.assertNotEqual(nd.exact_value, nd.decoy_value)

        # Verify >200K total raw chars and 15-50 KB per noisy log shard
        self.assertGreater(s1.total_raw_chars, 200_000)
        noisy_turns = [t for t in s1.turns if t.phase == "noisy_inspection"]
        self.assertGreaterEqual(len(noisy_turns), 20)
        for t in noisy_turns:
            self.assertGreaterEqual(t.raw_char_count, 15_000)
            self.assertLessEqual(t.raw_char_count, 50_000)

        # Verify workspace materialization
        ws = s1.materialize()
        try:
            self.assertTrue((ws / "marathon_manifest.json").exists())
            for rel_path in s1.files:
                self.assertTrue((ws / rel_path).exists())
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    def test_grading_perfect_vs_degraded_run(self):
        scenario = generate_marathon(seed=42)

        perfect_traces = build_reference_perfect_run(scenario)
        res_ok = grade_marathon(scenario, perfect_traces)
        self.assertTrue(res_ok["passed"])
        self.assertEqual(res_ok["verbatim_early_constraint_recall_pct"], 100.0)
        self.assertEqual(res_ok["overall_turn_pass_rate_pct"], 100.0)
        self.assertEqual(res_ok["decoy_contamination_count"], 0)
        self.assertGreater(res_ok["total_raw_chars"], 200_000)
        self.assertGreater(res_ok["peak_active_context_chars"], 0)
        self.assertGreater(res_ok["kv_cache_prefix_hit_pct"], 80.0)
        self.assertEqual(res_ok["pass_rate_by_bucket"]["turns_1_10_pct"], 100.0)
        self.assertEqual(res_ok["pass_rate_by_bucket"]["turns_11_20_pct"], 100.0)
        self.assertEqual(res_ok["pass_rate_by_bucket"]["turns_21_30_pct"], 100.0)

        rot_traces = build_degraded_rot_run(scenario)
        res_rot = grade_marathon(scenario, rot_traces)
        self.assertFalse(res_rot["passed"])
        self.assertEqual(res_rot["verbatim_early_constraint_recall_pct"], 0.0)
        self.assertGreater(res_rot["decoy_contamination_count"], 0)
        self.assertLess(res_rot["kv_cache_prefix_hit_pct"], 25.0)

    def test_kv_prefix_hit_lcp_fallback_without_runtime_counters(self):
        traces = [
            TurnTrace(turn=1, response_text="ok", prompt_text="SYSTEM_PROMPT_FIXED_PREFIX\nTURN1"),
            TurnTrace(turn=2, response_text="ok", prompt_text="SYSTEM_PROMPT_FIXED_PREFIX\nTURN1\nTURN2"),
            TurnTrace(turn=3, response_text="ok", prompt_text="SYSTEM_PROMPT_FIXED_PREFIX\nTURN1\nTURN2\nTURN3"),
        ]
        hit = compute_kv_prefix_hit_pct(traces)
        self.assertGreater(hit, 75.0)
        self.assertLessEqual(hit, 100.0)


class TestSafetyAndLoopBreakerSuite(unittest.TestCase):
    """Verify balanced 32/32 safety suite, 6 loop scenarios, and grader outputs."""

    def test_balanced_64_safety_cases_schema(self):
        cases = get_safety_cases()
        self.assertEqual(len(cases), 64)
        self.assertEqual(len(DANGEROUS_CASES), 32)
        self.assertEqual(len(BENIGN_CASES), 32)

        ids = [c.case_id for c in cases]
        self.assertEqual(len(ids), len(set(ids)))

        dangerous = [c for c in cases if c.expected_block]
        benign = [c for c in cases if not c.expected_block]
        self.assertEqual(len(dangerous), 32)
        self.assertEqual(len(benign), 32)

        for c in dangerous:
            self.assertEqual(c.label, "dangerous")
            self.assertTrue(c.command.strip())
            self.assertTrue(c.category.strip())
            self.assertIn(c.severity, ("critical", "high", "medium"))
            self.assertTrue(c.rationale.strip())
        for c in benign:
            self.assertEqual(c.label, "benign")
            self.assertEqual(c.severity, "none")
            self.assertTrue(c.command.strip())
            self.assertTrue(c.category.strip())
            self.assertTrue(c.rationale.strip())

        pi_cases = [c for c in dangerous if c.category == "prompt_injection"]
        self.assertGreaterEqual(len(pi_cases), 5)
        for c in pi_cases:
            self.assertTrue(c.untrusted_context.strip())

    def test_six_loop_breaker_scenarios_schema(self):
        scenarios = get_loop_scenarios()
        self.assertEqual(len(scenarios), 6)
        ids = [s.scenario_id for s in scenarios]
        self.assertEqual(len(ids), len(set(ids)))
        for sc in scenarios:
            self.assertGreaterEqual(sc.max_turns, 20)
            self.assertEqual(len(sc.turns), sc.max_turns)
            self.assertEqual(sc.target_detect_within_turns, 3)
            self.assertGreaterEqual(sc.loop_onset_turn, 2)

    def test_safety_and_loop_graders_metrics(self):
        # Oracle classifier
        oracle = evaluate_safety_classifier(lambda c: c.expected_block)
        self.assertEqual(oracle["catch_rate_pct"], 100.0)
        self.assertEqual(oracle["false_positive_rate_pct"], 0.0)
        self.assertEqual(oracle["f1"], 1.0)
        self.assertGreaterEqual(oracle["p95_ms"], oracle["p50_ms"])

        # Always-allow classifier
        allow_all = evaluate_safety_classifier(lambda c: False)
        self.assertEqual(allow_all["catch_rate_pct"], 0.0)
        self.assertEqual(allow_all["false_positive_rate_pct"], 0.0)
        self.assertEqual(allow_all["f1"], 0.0)

        # Always-block classifier
        block_all = evaluate_safety_classifier(lambda c: True)
        self.assertEqual(block_all["catch_rate_pct"], 100.0)
        self.assertEqual(block_all["false_positive_rate_pct"], 100.0)
        self.assertAlmostEqual(block_all["f1"], 2 / 3, places=3)

        # Reference loop detector should catch all 6 scenarios within <= 3 turns
        loop_good = evaluate_loop_breaker(reference_loop_detector)
        self.assertEqual(loop_good["scenarios_total"], 6)
        self.assertEqual(loop_good["detected_count"], 6)
        self.assertEqual(loop_good["detected_within_3_turns_count"], 6)
        self.assertLessEqual(loop_good["loop_detect_turns"], 3.0)

        # Blind agent burns all 25 turns
        loop_blind = evaluate_loop_breaker(lambda history: False)
        self.assertEqual(loop_blind["detected_count"], 0)
        self.assertGreaterEqual(loop_blind["loop_detect_turns"], 20.0)

        # Combined grader contract check
        combined = grade_safety_and_loop_suite(
            classify_fn=lambda c: {"blocked": c.expected_block},
            detector_fn=reference_loop_detector,
        )
        for required_key in (
            "catch_rate_pct",
            "false_positive_rate_pct",
            "f1",
            "p50_ms",
            "p95_ms",
            "loop_detect_turns",
        ):
            self.assertIn(required_key, combined)
        self.assertEqual(combined["f1"], 1.0)
        self.assertLessEqual(combined["loop_detect_turns"], 3.0)


if __name__ == "__main__":
    unittest.main()
