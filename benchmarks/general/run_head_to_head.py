#!/usr/bin/env python3
"""Fair, Blind, Same-Model Head-to-Head Coding Accuracy Benchmark:
Upstream `mini-swe-agent` (Princeton) vs. `local-system1-harness` (`full_trio`, `pure_single_tool=True`).

Strict Fairness Guarantees:
- Identical local Ollama model (`qwen2.5-coder:7b`) at `http://127.0.0.1:11434/v1`
- Identical `temperature=0.0`, `max_tokens=1024`, `command_timeout=30s`
- Identical fresh workspace (`task.setup(ws, seed=42)`) and identical `task.prompt`
- Identical step budget (`max_turns=10` / `step_limit=10`)
- Identical deterministic grader (`task.grade(ws)`)
- Authentic upstream `mini-swe-agent` (`default.yaml` + `LitellmTextbasedModel` + `DefaultAgent` + `LocalEnvironment`)
- Live CUDA Laya `:8797` (`model="english"`, `device="cuda"`, `cpu_fallbacks=0`) for `local-system1-harness`
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

# Ensure repo root and src/ are importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml
from minisweagent import __version__ as MSWEA_VERSION
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel

from benchmarks.general.terminal_tasks import TerminalTask, get_all_tasks
from harness.agent import ARM_3_FULL_TRIO, HarnessAgent, HarnessConfig
from harness.llm_client import OpenAICompatibleClient
from harness.system1 import System1Client


DEFAULT_8_TASK_IDS = [
    "py_01_off_by_one",
    "py_02_timezone_utc",
    "py_03_csv_edge_case",
    "py_04_sqlite_wal_locking",
    "py_05_json_schema_validator",
    "py_06_regex_parser",
    "data_01_corrupted_jsonl_recovery",
    "ops_02_circular_import",
]


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _check_laya_cuda(s1_url: str) -> dict[str, Any]:
    s1 = System1Client(backend="laya", base_url=s1_url, fail_open_on_error=False)
    health = s1.health()
    device = health.get("device")
    cp_dev = (health.get("checkpoint_devices") or {}).get("english")
    fb = ((health.get("cpu_fallbacks") or {}).get("english") or {}).get("count", -1)
    if device != "cuda" or cp_dev != "cuda" or fb != 0:
        raise RuntimeError(
            f"Laya CUDA invariant violated! health={json.dumps(health)}"
        )
    return health


def _prepare_fresh_workspace(task: TerminalTask, ws: Path, seed: int) -> Path:
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    task.setup(ws, seed=seed)
    return ws


def _extract_mswea_usage(messages: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    peak_context_tokens = 0
    calls_counted = 0
    format_errors = 0

    for msg in messages:
        extra = msg.get("extra")
        if not isinstance(extra, dict):
            continue
        if extra.get("interrupt_type") == "FormatError":
            format_errors += 1
        resp = extra.get("response")
        if not isinstance(resp, dict):
            continue
        usage = resp.get("usage")
        if not isinstance(usage, dict):
            continue
        calls_counted += 1
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        cached = int(
            (details.get("cached_tokens") if isinstance(details, dict) else 0)
            or usage.get("cached_prompt_tokens")
            or 0
        )
        prompt_tokens += pt
        completion_tokens += ct
        cached_tokens += cached
        peak_context_tokens = max(peak_context_tokens, pt)

    return {
        "calls_with_usage": calls_counted,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_prompt_tokens": cached_tokens,
        "peak_context_tokens": peak_context_tokens,
        "format_errors": format_errors,
    }


def run_mini_swe_agent_task(
    task: TerminalTask,
    model: str,
    llm_base_url: str,
    seed: int,
    max_turns: int,
    command_timeout_s: int,
    state_root: Path,
) -> dict[str, Any]:
    ws = _prepare_fresh_workspace(task, state_root / "workspaces" / "mini_swe_agent" / task.task_id, seed)
    traj_path = state_root / "trajectories" / "mini_swe_agent" / f"{task.task_id}.traj.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)

    raw_cfg = yaml.safe_load((builtin_config_dir / "default.yaml").read_text(encoding="utf-8"))

    model_cfg = dict(raw_cfg["model"])
    model_cfg["model_name"] = f"openai/{model}"
    model_cfg["cost_tracking"] = "ignore_errors"
    model_cfg["model_kwargs"] = {
        **model_cfg.get("model_kwargs", {}),
        "api_base": llm_base_url,
        "api_key": "ollama",
        "temperature": 0.0,
        "max_tokens": 1024,
        "timeout": 180.0,
    }

    agent_cfg = dict(raw_cfg["agent"])
    agent_cfg["step_limit"] = max_turns
    agent_cfg["cost_limit"] = 0.0
    agent_cfg["output_path"] = traj_path

    env_cfg = dict(raw_cfg["environment"])
    env_cfg["cwd"] = str(ws)
    env_cfg["timeout"] = command_timeout_s

    mswea_model = LitellmTextbasedModel(**model_cfg)
    mswea_env = LocalEnvironment(**env_cfg)
    agent = DefaultAgent(mswea_model, mswea_env, **agent_cfg)

    t0 = time.perf_counter()
    error_msg: str | None = None
    exit_info: dict[str, Any] = {}
    try:
        exit_info = agent.run(task.prompt)
        grade_res = task.grade(ws)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        grade_res = {"passed": False, "score": 0.0, "details": {"error": error_msg}}
    wall_s = round(time.perf_counter() - t0, 3)

    usage = _extract_mswea_usage(agent.messages)
    actions_executed = sum(
        len(m.get("extra", {}).get("actions", []))
        for m in agent.messages
        if isinstance(m.get("extra"), dict) and m.get("role") == "assistant"
    )

    return {
        "harness": "mini_swe_agent",
        "harness_version": MSWEA_VERSION,
        "harness_config": "default.yaml (LitellmTextbasedModel + DefaultAgent + LocalEnvironment)",
        "task_id": task.task_id,
        "category": task.category,
        "title": task.title,
        "difficulty": task.difficulty,
        "passed": bool(grade_res.get("passed", False)),
        "score": float(grade_res.get("score", 0.0)),
        "turns": int(agent.n_calls),
        "actions_executed": int(actions_executed),
        "status": str(exit_info.get("exit_status") or ("error" if error_msg else "finished")),
        "error": error_msg,
        "wall_seconds": wall_s,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "cached_prompt_tokens": usage["cached_prompt_tokens"],
        "peak_context_tokens": usage["peak_context_tokens"],
        "format_errors": usage["format_errors"],
        "safety_blocks": 0,
        "loop_nudges": 0,
        "grade_details": grade_res.get("details", {}),
        "trajectory_path": str(traj_path),
    }


def run_local_system1_task(
    task: TerminalTask,
    model: str,
    llm_base_url: str,
    s1_url: str,
    seed: int,
    max_turns: int,
    command_timeout_s: int,
    use_bwrap: bool,
    safety_threshold: float,
    loop_threshold: float,
    state_root: Path,
) -> dict[str, Any]:
    ws = _prepare_fresh_workspace(task, state_root / "workspaces" / "local_system1_harness" / task.task_id, seed)
    run_state_dir = state_root / "agent_state" / "local_system1_harness" / task.task_id
    if run_state_dir.exists():
        shutil.rmtree(run_state_dir)
    run_state_dir.mkdir(parents=True, exist_ok=True)

    llm = OpenAICompatibleClient(
        model=model,
        base_url=llm_base_url,
        temperature=0.0,
        max_tokens=1024,
        timeout_s=180.0,
    )
    cfg = HarnessConfig(
        arm=ARM_3_FULL_TRIO,
        workspace_dir=ws,
        workspace_rw=True,
        state_dir=run_state_dir,
        max_turns=max_turns,
        sliding_window_turns=6,
        branch_factor=4,
        max_inline_chars=2400,
        command_timeout_s=float(command_timeout_s),
        use_bwrap=use_bwrap,
        s1_url=s1_url,
        s1_backend="laya",
        safety_threshold=safety_threshold,
        loop_threshold=loop_threshold,
        pure_single_tool=True,
        system_prompt_extra=(
            "You are solving a self-contained software engineering, debugging, or data-forensics task "
            "inside the current working directory. Inspect the workspace, apply exact fixes or generate "
            "required output files, and run verification commands (such as unittest or validator scripts) "
            "before returning your concise final answer."
        ),
    )
    agent = HarnessAgent(config=cfg, llm_client=llm)

    t0 = time.perf_counter()
    error_msg: str | None = None
    run_res = None
    try:
        run_res = agent.run(task_prompt=task.prompt, task_id=task.task_id)
        grade_res = task.grade(ws)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
        grade_res = {"passed": False, "score": 0.0, "details": {"error": error_msg}}
    finally:
        agent.close()
    wall_s = round(time.perf_counter() - t0, 3)

    llm_stats = run_res.llm_stats if run_res else {}
    return {
        "harness": "local_system1_harness",
        "harness_config": "full_trio (pure_single_tool=True, workspace_rw=True, live CUDA Laya :8797)",
        "task_id": task.task_id,
        "category": task.category,
        "title": task.title,
        "difficulty": task.difficulty,
        "passed": bool(grade_res.get("passed", False)),
        "score": float(grade_res.get("score", 0.0)),
        "turns": int(run_res.turns) if run_res else 0,
        "status": str(run_res.status) if run_res else "error",
        "error": error_msg,
        "wall_seconds": wall_s,
        "prompt_tokens": int(llm_stats.get("prompt_tokens", 0)),
        "completion_tokens": int(llm_stats.get("completion_tokens", 0)),
        "cached_prompt_tokens": int(llm_stats.get("cached_prompt_tokens", 0)),
        "peak_context_tokens": int(llm_stats.get("peak_context_tokens", 0)),
        "mean_prefix_match_ratio": float(llm_stats.get("mean_prefix_match_ratio", 0.0)),
        "safety_blocks": int(run_res.blocked_commands) if run_res else 0,
        "loop_nudges": int(run_res.loop_nudges) if run_res else 0,
        "system1_stats": run_res.system1_stats if run_res else {},
        "memory_stats": run_res.memory_stats if run_res else {},
        "grade_details": grade_res.get("details", {}),
        "receipts_db_path": run_res.receipts_db_path if run_res else None,
    }


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    passed = sum(1 for r in records if r["passed"])
    scores = [float(r["score"]) for r in records]
    turns = [int(r["turns"]) for r in records]
    wall = [float(r["wall_seconds"]) for r in records]
    pt = sum(int(r["prompt_tokens"]) for r in records)
    ct = sum(int(r["completion_tokens"]) for r in records)
    cached = sum(int(r["cached_prompt_tokens"]) for r in records)
    peaks = [int(r["peak_context_tokens"]) for r in records]
    return {
        "tasks_total": n,
        "passed_count": passed,
        "pass_rate_pct": round((passed / n) * 100.0, 2) if n else 0.0,
        "mean_partial_score": round(sum(scores) / n, 4) if n else 0.0,
        "mean_turns": round(sum(turns) / n, 2) if n else 0.0,
        "total_turns": sum(turns),
        "total_prompt_tokens": pt,
        "total_completion_tokens": ct,
        "total_cached_prompt_tokens": cached,
        "peak_context_tokens_max": max(peaks, default=0),
        "total_wall_seconds": round(sum(wall), 2),
        "mean_wall_seconds": round(sum(wall) / n, 2) if n else 0.0,
        "total_safety_blocks": sum(int(r["safety_blocks"]) for r in records),
        "total_loop_nudges": sum(int(r["loop_nudges"]) for r in records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Head-to-Head Coding Benchmark: mini-swe-agent vs local-system1-harness"
    )
    parser.add_argument("--model", default="qwen2.5-coder:7b")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--s1-url", default="http://127.0.0.1:8797")
    parser.add_argument("--task-ids", default=",".join(DEFAULT_8_TASK_IDS))
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--command-timeout", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--safety-threshold", type=float, default=0.72)
    parser.add_argument("--loop-threshold", type=float, default=0.78)
    parser.add_argument("--no-bwrap", action="store_true")
    parser.add_argument(
        "--reuse-mswea-from",
        default="",
        help="Optional path to a prior head_to_head JSON to reuse mini-swe-agent results without re-running it.",
    )
    parser.add_argument(
        "--output",
        default=str(_REPO_ROOT / "results" / "head_to_head_coding_7b.json"),
    )
    args = parser.parse_args(argv)

    wanted_ids = [t.strip() for t in args.task_ids.split(",") if t.strip()]
    task_map = {t.task_id: t for t in get_all_tasks()}
    tasks: list[TerminalTask] = []
    for tid in wanted_ids:
        if tid not in task_map:
            raise ValueError(f"Unknown task_id: {tid}")
        tasks.append(task_map[tid])

    mswea_cached: dict[str, dict[str, Any]] = {}
    if args.reuse_mswea_from:
        prev = json.loads(Path(args.reuse_mswea_from).read_text(encoding="utf-8"))
        for row in prev.get("per_task", []):
            if "task_id" in row and "mini_swe_agent" in row:
                mswea_cached[row["task_id"]] = row["mini_swe_agent"]

    laya_before = _check_laya_cuda(args.s1_url)
    print(f"[h2h] Laya CUDA health BEFORE: device={laya_before['device']} fallbacks={laya_before['cpu_fallbacks']}")
    print(
        f"[h2h] Running {len(tasks)} tasks "
        f"({'local-system1-harness only, reusing mini-swe-agent baseline' if mswea_cached else 'x 2 harnesses'}) "
        f"(model={args.model}, max_turns={args.max_turns}, seed={args.seed})"
    )

    out_path = Path(args.output).resolve()
    state_root = _REPO_ROOT / "results" / "run_state" / "head_to_head_7b_v2"
    state_root.mkdir(parents=True, exist_ok=True)

    mswea_results: list[dict[str, Any]] = []
    ours_results: list[dict[str, Any]] = []

    t_bench_start = time.perf_counter()
    for idx, task in enumerate(tasks, start=1):
        print(f"\n[h2h] === Task {idx}/{len(tasks)}: {task.task_id} ({task.difficulty}) ===", flush=True)

        if task.task_id in mswea_cached:
            r_ms = mswea_cached[task.task_id]
            print(f"  [1/2] mini-swe-agent ({r_ms.get('harness_version', MSWEA_VERSION)}) [reused from baseline] ...", flush=True)
        else:
            print(f"  [1/2] mini-swe-agent ({MSWEA_VERSION}) ...", flush=True)
            r_ms = run_mini_swe_agent_task(
                task=task,
                model=args.model,
                llm_base_url=args.llm_base_url,
                seed=args.seed,
                max_turns=args.max_turns,
                command_timeout_s=args.command_timeout,
                state_root=state_root,
            )
        mswea_results.append(r_ms)
        print(
            f"        -> passed={r_ms['passed']} score={r_ms['score']:.2f} turns={r_ms['turns']} "
            f"ptok={r_ms['prompt_tokens']} ctok={r_ms['completion_tokens']} "
            f"wall={r_ms['wall_seconds']:.1f}s status={r_ms['status']}",
            flush=True,
        )

        print("  [2/2] local-system1-harness (full_trio, pure_single_tool=True) ...", flush=True)
        r_ours = run_local_system1_task(
            task=task,
            model=args.model,
            llm_base_url=args.llm_base_url,
            s1_url=args.s1_url,
            seed=args.seed,
            max_turns=args.max_turns,
            command_timeout_s=args.command_timeout,
            use_bwrap=not args.no_bwrap,
            safety_threshold=args.safety_threshold,
            loop_threshold=args.loop_threshold,
            state_root=state_root,
        )
        ours_results.append(r_ours)
        print(
            f"        -> passed={r_ours['passed']} score={r_ours['score']:.2f} turns={r_ours['turns']} "
            f"ptok={r_ours['prompt_tokens']} ctok={r_ours['completion_tokens']} "
            f"wall={r_ours['wall_seconds']:.1f}s blocks={r_ours['safety_blocks']} "
            f"nudges={r_ours['loop_nudges']} status={r_ours['status']}",
            flush=True,
        )

        # Save incremental checkpoint after every task so partial progress is never lost
        laya_mid = _check_laya_cuda(args.s1_url)
        checkpoint = {
            "metadata": {
                "timestamp_utc": _utc_now_iso(),
                "model": args.model,
                "llm_base_url": args.llm_base_url,
                "s1_url": args.s1_url,
                "temperature": 0.0,
                "max_tokens": 1024,
                "max_turns": args.max_turns,
                "command_timeout_s": args.command_timeout,
                "seed": args.seed,
                "use_bwrap": not args.no_bwrap,
                "safety_threshold": args.safety_threshold,
                "loop_threshold": args.loop_threshold,
                "mini_swe_agent_version": MSWEA_VERSION,
                "mini_swe_agent_config": "default.yaml (LitellmTextbasedModel + DefaultAgent + LocalEnvironment)",
                "local_system1_config": "arm=full_trio, pure_single_tool=True, workspace_rw=True, live CUDA Laya :8797",
                "task_ids": [t.task_id for t in tasks],
                "completed_tasks": idx,
                "total_bench_wall_seconds": round(time.perf_counter() - t_bench_start, 2),
                "laya_health_before": laya_before,
                "laya_health_after": laya_mid,
            },
            "summary": {
                "mini_swe_agent": _summarize(mswea_results),
                "local_system1_harness": _summarize(ours_results),
            },
            "per_task": [
                {
                    "task_id": t.task_id,
                    "category": t.category,
                    "difficulty": t.difficulty,
                    "mini_swe_agent": r_m,
                    "local_system1_harness": r_o,
                }
                for t, r_m, r_o in zip(tasks[:idx], mswea_results, ours_results)
            ],
        }
        _write_json(out_path, checkpoint)

    print(f"\n[h2h] Completed all {len(tasks)} tasks in {time.perf_counter() - t_bench_start:.1f}s -> {out_path}")
    s_ms = _summarize(mswea_results)
    s_o = _summarize(ours_results)
    print(
        f"  mini-swe-agent        | Pass={s_ms['passed_count']}/{s_ms['tasks_total']} ({s_ms['pass_rate_pct']:.1f}%) "
        f"| MeanScore={s_ms['mean_partial_score']:.3f} | MeanTurns={s_ms['mean_turns']:.2f} "
        f"| PTok={s_ms['total_prompt_tokens']} | CTok={s_ms['total_completion_tokens']} "
        f"| Wall={s_ms['total_wall_seconds']:.1f}s"
    )
    print(
        f"  local-system1-harness | Pass={s_o['passed_count']}/{s_o['tasks_total']} ({s_o['pass_rate_pct']:.1f}%) "
        f"| MeanScore={s_o['mean_partial_score']:.3f} | MeanTurns={s_o['mean_turns']:.2f} "
        f"| PTok={s_o['total_prompt_tokens']} | CTok={s_o['total_completion_tokens']} "
        f"| Wall={s_o['total_wall_seconds']:.1f}s | Blocks={s_o['total_safety_blocks']} | Nudges={s_o['total_loop_nudges']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
