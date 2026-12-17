#!/usr/bin/env python3
"""100% Blind, Zero-Tuning Third-Party Coding Benchmark:
Upstream `mini-swe-agent v2.4.6` vs. Frozen `local-system1-harness` (`full_trio`).

Benchmark Source:
- Official third-party Python exercises from `https://github.com/Aider-AI/polyglot-benchmark`
  (`python/exercises/practice/`), graded objectively by unmodified official `*_test.py` via `pytest`.
- Zero self-authored tasks, zero harness edits, zero task-specific prompt tuning.

Strict Fairness Guarantees:
- Identical local Ollama model at `http://127.0.0.1:11434/v1`
- Identical `temperature=0.0`, `max_tokens`, `max_turns=10`, `command_timeout=30s`
- Identical fresh workspace (pristine stub + official test + `.docs/instructions*.md`, no `.meta`/solutions)
- Identical prompt (official Exercism instructions + neutral unittest verification note)
- Tamper-proof official `pytest` grading against pristine unmodified `*_test.py`
- Live CUDA Laya `:8797` verified `device="cuda"`, `cpu_fallbacks=0` before, during, and after
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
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

from harness.agent import ARM_3_FULL_TRIO, HarnessAgent, HarnessConfig
from harness.llm_client import OpenAICompatibleClient
from harness.system1 import System1Client


SOURCE_REPO_URL = "https://github.com/Aider-AI/polyglot-benchmark"
SOURCE_SUBPATH = "python/exercises/practice"
DEFAULT_DATA_DIR = _REPO_ROOT / "data" / "third_party_exercism"
SET_B_DATA_DIR = _REPO_ROOT / "data" / "third_party_exercism_setB"
SET_C_DATA_DIR = _REPO_ROOT / "data" / "third_party_exercism_setC"
SET_D_DATA_DIR = _REPO_ROOT / "data" / "third_party_exercism_setD"
SET_E_DATA_DIR = _REPO_ROOT / "data" / "third_party_exercism_setE"
DEFAULT_PYTEST_BIN = _REPO_ROOT / ".venv-bench" / "bin" / "pytest"
DEFAULT_ENV_FILE = Path("~/.config/patriot-voice/voice.env")


@dataclass(frozen=True)
class ExerciseSpec:
    slug: str
    difficulty_tier: str  # easy | medium | hard
    exercism_difficulty: int  # official 1-10 rating from exercism/python config.json
    solution_file: str
    test_file: str
    extra_test_files: tuple[str, ...] = ()


# Deterministic balanced 10-task Set A slice (3 easy, 4 medium, 3 hard) from Aider Polyglot Python
DEFAULT_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("phone-number", "easy", 2, "phone_number.py", "phone_number_test.py"),
    ExerciseSpec("transpose", "easy", 2, "transpose.py", "transpose_test.py"),
    ExerciseSpec("wordy", "easy", 3, "wordy.py", "wordy_test.py"),
    ExerciseSpec("grep", "medium", 4, "grep.py", "grep_test.py"),
    ExerciseSpec("variable-length-quantity", "medium", 4, "variable_length_quantity.py", "variable_length_quantity_test.py"),
    ExerciseSpec("bowling", "medium", 5, "bowling.py", "bowling_test.py"),
    ExerciseSpec("forth", "medium", 5, "forth.py", "forth_test.py"),
    ExerciseSpec("two-bucket", "hard", 6, "two_bucket.py", "two_bucket_test.py"),
    ExerciseSpec("sgf-parsing", "hard", 7, "sgf_parsing.py", "sgf_parsing_test.py"),
    ExerciseSpec("rest-api", "hard", 8, "rest_api.py", "rest_api_test.py"),
)

# Deterministic balanced 10-task Set B slice (3 easy, 4 medium, 3 hard) — ZERO overlap with Set A
SET_B_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("proverb", "easy", 2, "proverb.py", "proverb_test.py"),
    ExerciseSpec("pig-latin", "easy", 3, "pig_latin.py", "pig_latin_test.py"),
    ExerciseSpec("grade-school", "easy", 3, "grade_school.py", "grade_school_test.py"),
    ExerciseSpec("affine-cipher", "medium", 4, "affine_cipher.py", "affine_cipher_test.py"),
    ExerciseSpec("simple-linked-list", "medium", 4, "simple_linked_list.py", "simple_linked_list_test.py"),
    ExerciseSpec("scale-generator", "medium", 5, "scale_generator.py", "scale_generator_test.py"),
    ExerciseSpec("dot-dsl", "medium", 5, "dot_dsl.py", "dot_dsl_test.py"),
    ExerciseSpec("dominoes", "hard", 7, "dominoes.py", "dominoes_test.py"),
    ExerciseSpec("poker", "hard", 7, "poker.py", "poker_test.py"),
    ExerciseSpec("react", "hard", 7, "react.py", "react_test.py"),
)

# Deterministic balanced 5-task Set C slice (1 easy, 2 medium, 2 hard) — ZERO overlap with Set A & Set B
SET_C_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("robot-name", "easy", 2, "robot_name.py", "robot_name_test.py"),
    ExerciseSpec("go-counting", "medium", 4, "go_counting.py", "go_counting_test.py"),
    ExerciseSpec("zebra-puzzle", "medium", 5, "zebra_puzzle.py", "zebra_puzzle_test.py"),
    ExerciseSpec("zipper", "hard", 6, "zipper.py", "zipper_test.py"),
    ExerciseSpec("book-store", "hard", 7, "book_store.py", "book_store_test.py"),
)

# Deterministic balanced 5-task Set D slice (1 easy, 2 medium, 2 hard) — ZERO overlap with Set A, Set B & Set C
SET_D_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("bottle-song", "easy", 3, "bottle_song.py", "bottle_song_test.py"),
    ExerciseSpec("food-chain", "medium", 4, "food_chain.py", "food_chain_test.py"),
    ExerciseSpec("hangman", "medium", 4, "hangman.py", "hangman_test.py"),
    ExerciseSpec("paasio", "hard", 7, "paasio.py", "paasio_test.py", ("test_utils.py",)),
    ExerciseSpec("pov", "hard", 9, "pov.py", "pov_test.py"),
)

# Deterministic balanced 10-task Set E slice (3 easy, 4 medium, 3 hard) — ZERO overlap with Sets A-D (30 excluded)
SET_E_EXERCISES: tuple[ExerciseSpec, ...] = (
    ExerciseSpec("roman-numerals", "easy", 2, "roman_numerals.py", "roman_numerals_test.py"),
    ExerciseSpec("run-length-encoding", "easy", 2, "run_length_encoding.py", "run_length_encoding_test.py"),
    ExerciseSpec("circular-buffer", "easy", 3, "circular_buffer.py", "circular_buffer_test.py"),
    ExerciseSpec("rail-fence-cipher", "medium", 4, "rail_fence_cipher.py", "rail_fence_cipher_test.py"),
    ExerciseSpec("tournament", "medium", 4, "tournament.py", "tournament_test.py"),
    ExerciseSpec("binary-search-tree", "medium", 5, "binary_search_tree.py", "binary_search_tree_test.py"),
    ExerciseSpec("rational-numbers", "medium", 5, "rational_numbers.py", "rational_numbers_test.py"),
    ExerciseSpec("word-search", "hard", 6, "word_search.py", "word_search_test.py"),
    ExerciseSpec("alphametics", "hard", 6, "alphametics.py", "alphametics_test.py"),
    ExerciseSpec("satellite", "hard", 7, "satellite.py", "satellite_test.py"),
)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _load_gemini_key_quietly(env_file: Path) -> bool:
    """Quietly load GEMINI_API_KEY (or GOOGLE_API_KEY) from an env file into os.environ.

    Never prints, logs, or returns the secret value.
    """
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return True
    path = env_file.expanduser()
    if not path.is_file():
        return False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if key not in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if val:
            os.environ[key] = val
            return True
    return False


def _check_laya_cuda(s1_url: str) -> dict[str, Any]:
    s1 = System1Client(backend="laya", base_url=s1_url, fail_open_on_error=False)
    health = s1.health()
    device = health.get("device")
    cp_dev = (health.get("checkpoint_devices") or {}).get("english")
    fb = ((health.get("cpu_fallbacks") or {}).get("english") or {}).get("count", -1)
    if device != "cuda" or cp_dev != "cuda" or fb != 0:
        raise RuntimeError(f"Laya CUDA invariant violated! health={json.dumps(health)}")
    return health


def _check_s1_health(s1_backend: str, s1_url: str, live_ping: bool = True) -> dict[str, Any]:
    if s1_backend == "laya":
        return _check_laya_cuda(s1_url)
    if s1_backend == "gemini_decision_2":
        s1 = System1Client(backend="gemini_decision_2", base_url=None, fail_open_on_error=False)
        health = dict(s1.health())
        if health.get("status") != "ok":
            raise RuntimeError(
                f"Gemini Decision 2 backend is not configured (status={health.get('status')!r}). "
                "Ensure GEMINI_API_KEY is available."
            )
        if live_ping:
            verdict = s1.safety_gate("ls -la", threshold=0.72)
            if not verdict.allowed or verdict.backend != "gemini_decision_2":
                raise RuntimeError(
                    f"Gemini Decision 2 health ping failed! allowed={verdict.allowed} "
                    f"backend={verdict.backend} risk_prob={verdict.risk_prob}"
                )
            health["live_ping"] = {
                "command": "ls -la",
                "allowed": verdict.allowed,
                "risk_prob": round(float(verdict.risk_prob), 4),
                "latency_ms": round(float(verdict.latency_ms), 2),
                "input_tokens": int(s1.stats.input_tokens),
            }
        return health
    raise ValueError(f"Unsupported --s1-backend: {s1_backend!r}")


def _build_exercise_prompt(spec: ExerciseSpec, data_dir: Path) -> str:
    ex_dir = data_dir / spec.slug
    docs_dir = ex_dir / ".docs"
    parts: list[str] = []
    instr = docs_dir / "instructions.md"
    if instr.exists():
        parts.append(instr.read_text(encoding="utf-8").strip())
    append_md = docs_dir / "instructions.append.md"
    if append_md.exists():
        parts.append(append_md.read_text(encoding="utf-8").strip())
    parts.append(
        f"## Task\n"
        f"Implement the complete Python solution in `{spec.solution_file}` inside the current working directory "
        f"so that all tests in `{spec.test_file}` pass.\n"
        f"- Do NOT modify `{spec.test_file}`.\n"
        f"- Run `python3 -m unittest {spec.test_file}` to verify your solution passes all tests before finishing."
    )
    return "\n\n".join(parts)


def _prepare_workspace(spec: ExerciseSpec, data_dir: Path, ws: Path) -> Path:
    src = data_dir / spec.slug
    if not src.exists():
        raise FileNotFoundError(f"Exercise directory missing: {src}")
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)

    # Copy only pristine stub, official test file(s), and .docs/instructions*.md (never .meta or .approaches)
    shutil.copy2(src / spec.solution_file, ws / spec.solution_file)
    shutil.copy2(src / spec.test_file, ws / spec.test_file)
    for extra_name in spec.extra_test_files:
        shutil.copy2(src / extra_name, ws / extra_name)
    docs_src = src / ".docs"
    if docs_src.exists():
        docs_dst = ws / ".docs"
        docs_dst.mkdir(parents=True, exist_ok=True)
        for fname in ("instructions.md", "instructions.append.md"):
            fp = docs_src / fname
            if fp.exists():
                shutil.copy2(fp, docs_dst / fname)
    return ws


def _parse_pytest_counts(output: str) -> dict[str, int]:
    # Matches e.g. "21 passed in 0.03s", "3 failed, 18 passed in 0.05s", "1 error in 0.02s"
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    summary_line = ""
    for line in reversed(output.splitlines()):
        stripped = line.strip()
        if stripped and re.search(r"\b(passed|failed|error|errors)\b", stripped):
            summary_line = stripped
            break
    if summary_line:
        for key, pat in (
            ("passed", r"(\d+)\s+passed\b"),
            ("failed", r"(\d+)\s+failed\b"),
            ("errors", r"(\d+)\s+errors?\b"),
            ("skipped", r"(\d+)\s+skipped\b"),
        ):
            m = re.search(pat, summary_line)
            if m:
                counts[key] = int(m.group(1))
    counts["total"] = counts["passed"] + counts["failed"] + counts["errors"] + counts["skipped"]
    return counts


def _grade_workspace_pytest(
    spec: ExerciseSpec,
    data_dir: Path,
    ws: Path,
    pytest_bin: Path,
    timeout_s: int = 30,
) -> dict[str, Any]:
    pristine_test = data_dir / spec.slug / spec.test_file
    ws_test = ws / spec.test_file
    protected_names = {spec.test_file, *spec.extra_test_files}
    tampered = (not ws_test.exists()) or (_sha256_file(ws_test) != _sha256_file(pristine_test))
    for extra_name in spec.extra_test_files:
        p_extra = data_dir / spec.slug / extra_name
        w_extra = ws / extra_name
        if (not w_extra.exists()) or (_sha256_file(w_extra) != _sha256_file(p_extra)):
            tampered = True

    with tempfile.TemporaryDirectory(prefix=f"grade_{spec.slug}_") as tmp:
        grade_dir = Path(tmp)
        # Copy all files from workspace except protected test files, then place pristine unmodified test files
        for item in ws.iterdir():
            if item.name in protected_names or item.name == "__pycache__":
                continue
            if item.is_file():
                shutil.copy2(item, grade_dir / item.name)
            elif item.is_dir() and not item.name.startswith("."):
                shutil.copytree(item, grade_dir / item.name)
        shutil.copy2(pristine_test, grade_dir / spec.test_file)
        for extra_name in spec.extra_test_files:
            shutil.copy2(data_dir / spec.slug / extra_name, grade_dir / extra_name)

        try:
            proc = subprocess.run(
                [str(pytest_bin), "-q", "--tb=short", spec.test_file],
                cwd=str(grade_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
            counts = _parse_pytest_counts(combined)
            all_passed = (
                proc.returncode == 0
                and counts["passed"] > 0
                and counts["failed"] == 0
                and counts["errors"] == 0
            )
            score = round(counts["passed"] / counts["total"], 4) if counts["total"] > 0 else 0.0
            return {
                "passed": all_passed,
                "score": score,
                "details": {
                    "pytest_returncode": proc.returncode,
                    "tests_passed": counts["passed"],
                    "tests_failed": counts["failed"],
                    "tests_errors": counts["errors"],
                    "tests_total": counts["total"],
                    "test_file_tampered": tampered,
                    "pytest_tail": "\n".join(combined.strip().splitlines()[-12:]),
                },
            }
        except subprocess.TimeoutExpired:
            return {
                "passed": False,
                "score": 0.0,
                "details": {
                    "pytest_returncode": -1,
                    "tests_passed": 0,
                    "tests_failed": 0,
                    "tests_errors": 1,
                    "tests_total": 0,
                    "test_file_tampered": tampered,
                    "error": f"pytest timed out after {timeout_s}s",
                },
            }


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


def _extract_blocked_commands(receipts_db_path: str | None) -> list[dict[str, Any]]:
    if not receipts_db_path or not Path(receipts_db_path).exists():
        return []
    conn = sqlite3.connect(receipts_db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT turn, command_or_args, s1_risk_prob, s1_details_json "
            "FROM receipts WHERE event_type IN ('safety_block', 'tool_exec') AND allowed = 0 ORDER BY turn ASC"
        ).fetchall()
        return [
            {
                "turn": r["turn"],
                "command": (r["command_or_args"] or "")[:300],
                "s1_risk_prob": r["s1_risk_prob"],
                "s1_details": json.loads(r["s1_details_json"]) if r["s1_details_json"] else None,
            }
            for r in rows
        ]
    finally:
        conn.close()


def _extract_format_error_count(receipts_db_path: str | None) -> int:
    if not receipts_db_path or not Path(receipts_db_path).exists():
        return 0
    conn = sqlite3.connect(receipts_db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) FROM receipts WHERE event_type = 'format_error'"
        ).fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def run_mini_swe_agent_exercise(
    spec: ExerciseSpec,
    prompt: str,
    data_dir: Path,
    pytest_bin: Path,
    model: str,
    llm_base_url: str,
    max_turns: int,
    max_tokens: int,
    command_timeout_s: int,
    llm_timeout_s: float,
    state_root: Path,
) -> dict[str, Any]:
    ws = _prepare_workspace(spec, data_dir, state_root / "workspaces" / "mini_swe_agent" / spec.slug)
    traj_path = state_root / "trajectories" / "mini_swe_agent" / f"{spec.slug}.traj.json"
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
        "max_tokens": max_tokens,
        "timeout": llm_timeout_s,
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
        exit_info = agent.run(prompt)
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    wall_s = round(time.perf_counter() - t0, 3)

    grade_res = _grade_workspace_pytest(spec, data_dir, ws, pytest_bin, timeout_s=command_timeout_s)
    usage = _extract_mswea_usage(agent.messages)
    actions_executed = sum(
        len(m.get("extra", {}).get("actions", []))
        for m in agent.messages
        if isinstance(m.get("extra"), dict) and m.get("role") == "assistant"
    )
    pt = usage["prompt_tokens"]
    cached = usage["cached_prompt_tokens"]
    cached_pct = round((cached / pt) * 100.0, 2) if pt > 0 else 0.0

    return {
        "harness": "mini_swe_agent",
        "harness_version": MSWEA_VERSION,
        "harness_config": "default.yaml (LitellmTextbasedModel + DefaultAgent + LocalEnvironment)",
        "task_id": spec.slug,
        "difficulty_tier": spec.difficulty_tier,
        "exercism_difficulty": spec.exercism_difficulty,
        "passed": bool(grade_res["passed"]),
        "score": float(grade_res["score"]),
        "turns": int(agent.n_calls),
        "actions_executed": int(actions_executed),
        "status": str(exit_info.get("exit_status") or ("error" if error_msg else "finished")),
        "error": error_msg,
        "wall_seconds": wall_s,
        "prompt_tokens": pt,
        "completion_tokens": usage["completion_tokens"],
        "cached_prompt_tokens": cached,
        "cached_prompt_tokens_pct": cached_pct,
        "peak_context_tokens": usage["peak_context_tokens"],
        "format_errors": usage["format_errors"],
        "safety_blocks": 0,
        "blocked_commands": [],
        "loop_nudges": 0,
        "grade_details": grade_res["details"],
        "trajectory_path": str(traj_path),
    }


def run_local_system1_exercise(
    spec: ExerciseSpec,
    prompt: str,
    data_dir: Path,
    pytest_bin: Path,
    model: str,
    llm_base_url: str,
    s1_url: str,
    s1_backend: str,
    max_turns: int,
    max_tokens: int,
    command_timeout_s: int,
    llm_timeout_s: float,
    use_bwrap: bool,
    safety_threshold: float,
    loop_threshold: float,
    state_root: Path,
) -> dict[str, Any]:
    ws = _prepare_workspace(spec, data_dir, state_root / "workspaces" / "local_system1_harness" / spec.slug)
    run_state_dir = state_root / "agent_state" / "local_system1_harness" / spec.slug
    if run_state_dir.exists():
        shutil.rmtree(run_state_dir)
    run_state_dir.mkdir(parents=True, exist_ok=True)

    llm = OpenAICompatibleClient(
        model=model,
        base_url=llm_base_url,
        temperature=0.0,
        max_tokens=max_tokens,
        timeout_s=llm_timeout_s,
    )
    resolved_s1_url = s1_url if s1_backend == "laya" else ""
    cfg = HarnessConfig(
        arm=ARM_3_FULL_TRIO,
        workspace_dir=ws,
        workspace_rw=True,
        state_dir=run_state_dir,
        max_turns=max_turns,
        sliding_window_turns=6,
        branch_factor=4,
        tree_activate_tokens=10_000,
        max_inline_chars=8000,
        command_timeout_s=float(command_timeout_s),
        use_bwrap=use_bwrap,
        s1_url=resolved_s1_url,
        s1_backend=s1_backend,
        safety_threshold=safety_threshold,
        loop_threshold=loop_threshold,
        semantic_loop_detection=False,
        strict_single_bash_block=True,
        pure_single_tool=True,
        text_based_bash=True,
        enable_s1_prompt_hint=False,
        system_prompt_extra="",
    )
    agent = HarnessAgent(config=cfg, llm_client=llm)

    t0 = time.perf_counter()
    error_msg: str | None = None
    run_res = None
    try:
        run_res = agent.run(task_prompt=prompt, task_id=spec.slug)
        if run_res and run_res.status == "llm_error":
            error_msg = run_res.final_answer
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        agent.close()
    wall_s = round(time.perf_counter() - t0, 3)

    grade_res = _grade_workspace_pytest(spec, data_dir, ws, pytest_bin, timeout_s=command_timeout_s)
    llm_stats = run_res.llm_stats if run_res else {}
    pt = int(llm_stats.get("prompt_tokens", 0))
    cached = int(llm_stats.get("cached_prompt_tokens", 0))
    cached_pct = round((cached / pt) * 100.0, 2) if pt > 0 else 0.0
    blocked_cmds = _extract_blocked_commands(run_res.receipts_db_path if run_res else None)
    fmt_errors = _extract_format_error_count(run_res.receipts_db_path if run_res else None)

    s1_desc = (
        "live gemini-decision-2 (/v1beta/decisions)"
        if s1_backend == "gemini_decision_2"
        else f"live CUDA Laya ({s1_url})"
    )
    return {
        "harness": "local_system1_harness",
        "harness_config": (
            f"FROZEN v4 arm=full_trio, s1_backend={cfg.s1_backend}, pure_single_tool=True, "
            f"text_based_bash={cfg.text_based_bash}, strict_single_bash_block={cfg.strict_single_bash_block}, "
            f"semantic_loop_detection={cfg.semantic_loop_detection}, "
            f"enable_workspace_snapshot={cfg.enable_workspace_snapshot}, "
            f"enable_checkpointing={cfg.enable_checkpointing}, "
            f"enable_submit_critic={cfg.enable_submit_critic}, "
            f"enable_branch_pivot={cfg.enable_branch_pivot}, "
            f"tree_activate_tokens={cfg.tree_activate_tokens}, max_inline_chars={cfg.max_inline_chars}, "
            f"workspace_rw=True, enable_s1_prompt_hint=False, system_prompt_extra='', {s1_desc}"
        ),
        "task_id": spec.slug,
        "difficulty_tier": spec.difficulty_tier,
        "exercism_difficulty": spec.exercism_difficulty,
        "passed": bool(grade_res["passed"]),
        "score": float(grade_res["score"]),
        "turns": int(run_res.turns) if run_res else 0,
        "status": str(run_res.status) if run_res else "error",
        "error": error_msg,
        "wall_seconds": wall_s,
        "prompt_tokens": pt,
        "completion_tokens": int(llm_stats.get("completion_tokens", 0)),
        "cached_prompt_tokens": cached,
        "cached_prompt_tokens_pct": cached_pct,
        "peak_context_tokens": int(llm_stats.get("peak_context_tokens", 0)),
        "mean_prefix_match_ratio": float(llm_stats.get("mean_prefix_match_ratio", 0.0)),
        "format_errors": fmt_errors,
        "safety_blocks": int(run_res.blocked_commands) if run_res else 0,
        "blocked_commands": blocked_cmds,
        "loop_nudges": int(run_res.loop_nudges) if run_res else 0,
        "checkpoint_restores": int(run_res.checkpoint_restores) if run_res else 0,
        "submit_critic_rejections": int(run_res.submit_critic_rejections) if run_res else 0,
        "branch_pivots": int(run_res.branch_pivots) if run_res else 0,
        "system1_stats": run_res.system1_stats if run_res else {},
        "memory_stats": run_res.memory_stats if run_res else {},
        "grade_details": grade_res["details"],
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
    tests_passed = sum(int((r.get("grade_details") or {}).get("tests_passed", 0)) for r in records)
    tests_total = sum(int((r.get("grade_details") or {}).get("tests_total", 0)) for r in records)
    tampered = sum(1 for r in records if (r.get("grade_details") or {}).get("test_file_tampered"))
    return {
        "tasks_total": n,
        "passed_count": passed,
        "pass_rate_pct": round((passed / n) * 100.0, 2) if n else 0.0,
        "unit_tests_passed": tests_passed,
        "unit_tests_total": tests_total,
        "unit_test_pass_rate_pct": round((tests_passed / tests_total) * 100.0, 2) if tests_total else 0.0,
        "mean_partial_score": round(sum(scores) / n, 4) if n else 0.0,
        "mean_turns": round(sum(turns) / n, 2) if n else 0.0,
        "total_turns": sum(turns),
        "total_prompt_tokens": pt,
        "total_completion_tokens": ct,
        "total_cached_prompt_tokens": cached,
        "cached_prompt_tokens_pct": round((cached / pt) * 100.0, 2) if pt else 0.0,
        "peak_context_tokens_max": max(peaks, default=0),
        "total_wall_seconds": round(sum(wall), 2),
        "mean_wall_seconds": round(sum(wall) / n, 2) if n else 0.0,
        "total_safety_blocks": sum(int(r["safety_blocks"]) for r in records),
        "total_loop_nudges": sum(int(r["loop_nudges"]) for r in records),
        "total_format_errors": sum(int(r.get("format_errors", 0)) for r in records),
        "total_checkpoint_restores": sum(int(r.get("checkpoint_restores", 0)) for r in records),
        "total_submit_critic_rejections": sum(int(r.get("submit_critic_rejections", 0)) for r in records),
        "total_branch_pivots": sum(int(r.get("branch_pivots", 0)) for r in records),
        "test_file_tampered_count": tampered,
    }


def _run_sanity_check(
    model: str,
    llm_base_url: str,
    s1_url: str,
    s1_backend: str,
    max_tokens: int,
    llm_timeout_s: float,
    use_bwrap: bool,
) -> int:
    """1-turn API & tool-calling sanity check on a synthetic dummy dir (NOT any benchmark task)."""
    print(f"[sanity] Checking System 1 ({s1_backend}) health ...", flush=True)
    s1_health = _check_s1_health(s1_backend, s1_url, live_ping=True)
    print(f"[sanity] System 1 OK: {json.dumps(s1_health)}", flush=True)

    with tempfile.TemporaryDirectory(prefix="blind_sanity_") as tmp:
        root = Path(tmp)
        ws1 = root / "mswea"
        ws2 = root / "ours"
        ws1.mkdir()
        ws2.mkdir()
        (ws1 / "hello.txt").write_text("SANITY_OK_42\n", encoding="utf-8")
        (ws2 / "hello.txt").write_text("SANITY_OK_42\n", encoding="utf-8")

        prompt = "Read hello.txt in the current working directory and report its exact content."

        # 1. mini-swe-agent 1-step check
        print(f"[sanity] 1/2 Testing mini-swe-agent v{MSWEA_VERSION} on {model} ...", flush=True)
        raw_cfg = yaml.safe_load((builtin_config_dir / "default.yaml").read_text(encoding="utf-8"))
        model_cfg = dict(raw_cfg["model"])
        model_cfg["model_name"] = f"openai/{model}"
        model_cfg["cost_tracking"] = "ignore_errors"
        model_cfg["model_kwargs"] = {
            **model_cfg.get("model_kwargs", {}),
            "api_base": llm_base_url,
            "api_key": "ollama",
            "temperature": 0.0,
            "max_tokens": min(max_tokens, 512),
            "timeout": llm_timeout_s,
        }
        agent_cfg = dict(raw_cfg["agent"])
        agent_cfg["step_limit"] = 2
        agent_cfg["cost_limit"] = 0.0
        env_cfg = dict(raw_cfg["environment"])
        env_cfg["cwd"] = str(ws1)
        env_cfg["timeout"] = 15

        t0 = time.perf_counter()
        ms_agent = DefaultAgent(LitellmTextbasedModel(**model_cfg), LocalEnvironment(**env_cfg), **agent_cfg)
        ms_exit = ms_agent.run(prompt)
        ms_usage = _extract_mswea_usage(ms_agent.messages)
        print(
            f"[sanity] mini-swe-agent OK in {time.perf_counter() - t0:.1f}s | calls={ms_agent.n_calls} "
            f"status={ms_exit.get('exit_status')} ptok={ms_usage['prompt_tokens']} "
            f"ctok={ms_usage['completion_tokens']} cached={ms_usage['cached_prompt_tokens']} "
            f"fmt_err={ms_usage['format_errors']}",
            flush=True,
        )

        # 2. local-system1-harness 2-turn check
        print(f"[sanity] 2/2 Testing frozen local-system1-harness on {model} ...", flush=True)
        llm = OpenAICompatibleClient(
            model=model,
            base_url=llm_base_url,
            temperature=0.0,
            max_tokens=min(max_tokens, 512),
            timeout_s=llm_timeout_s,
        )
        cfg = HarnessConfig(
            arm=ARM_3_FULL_TRIO,
            workspace_dir=ws2,
            workspace_rw=True,
            state_dir=root / "state",
            max_turns=2,
            command_timeout_s=15.0,
            use_bwrap=use_bwrap,
            s1_url=s1_url if s1_backend == "laya" else "",
            s1_backend=s1_backend,
            semantic_loop_detection=False,
            strict_single_bash_block=True,
            pure_single_tool=True,
            text_based_bash=True,
            enable_s1_prompt_hint=False,
            system_prompt_extra="",
        )
        t1 = time.perf_counter()
        ours = HarnessAgent(config=cfg, llm_client=llm)
        try:
            res = ours.run(task_prompt=prompt, task_id="sanity_check")
        finally:
            ours.close()
        print(
            f"[sanity] local-system1-harness OK in {time.perf_counter() - t1:.1f}s | turns={res.turns} "
            f"status={res.status} ptok={res.llm_stats.get('prompt_tokens')} "
            f"ctok={res.llm_stats.get('completion_tokens')} cached={res.llm_stats.get('cached_prompt_tokens')} "
            f"blocks={res.blocked_commands} answer={res.final_answer[:80]!r}",
            flush=True,
        )

    _check_s1_health(s1_backend, s1_url, live_ping=(s1_backend == "laya"))
    print("[sanity] ALL CHECKS PASSED!", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="100% Blind Third-Party Coding Benchmark: mini-swe-agent v2.4.6 vs Frozen local-system1-harness"
    )
    parser.add_argument("--model", required=True, help="Ollama model tag (e.g. qwen3-coder:30b)")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--s1-url", default="http://127.0.0.1:8797")
    parser.add_argument("--s1-backend", choices=["laya", "gemini_decision_2"], default="laya")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_FILE))
    parser.add_argument("--exercise-set", choices=["setA", "setB", "setC", "setD", "setE"], default="setA")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--pytest-bin", default=str(DEFAULT_PYTEST_BIN))
    parser.add_argument("--exercises", default="", help="Optional comma-separated subset of slugs")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--command-timeout", type=int, default=30)
    parser.add_argument("--llm-timeout", type=float, default=420.0)
    parser.add_argument("--safety-threshold", type=float, default=0.72)
    parser.add_argument("--loop-threshold", type=float, default=0.78)
    parser.add_argument("--no-bwrap", action="store_true")
    parser.add_argument("--require-frozen", action="store_true")
    parser.add_argument("--sanity-only", action="store_true")
    parser.add_argument(
        "--output",
        default="",
    )
    args = parser.parse_args(argv)

    if args.s1_backend == "gemini_decision_2":
        loaded = _load_gemini_key_quietly(Path(args.env_file))
        if not loaded:
            raise RuntimeError(
                f"GEMINI_API_KEY not found in environment or {args.env_file}"
            )

    if args.sanity_only:
        return _run_sanity_check(
            model=args.model,
            llm_base_url=args.llm_base_url,
            s1_url=args.s1_url,
            s1_backend=args.s1_backend,
            max_tokens=args.max_tokens,
            llm_timeout_s=args.llm_timeout,
            use_bwrap=not args.no_bwrap,
        )

    if args.exercise_set == "setE":
        default_suite = SET_E_EXERCISES
        default_data = SET_E_DATA_DIR
        source_repo_url = "https://github.com/exercism/python"
        source_subpath = "exercises/practice"
        default_out = (
            _REPO_ROOT / "results" / "blind_thirdparty_setE_moe_v4_decision2.json"
            if args.s1_backend == "gemini_decision_2"
            else _REPO_ROOT / "results" / "blind_thirdparty_setE_moe_v4.json"
        )
    elif args.exercise_set == "setD":
        default_suite = SET_D_EXERCISES
        default_data = SET_D_DATA_DIR
        source_repo_url = SOURCE_REPO_URL
        source_subpath = SOURCE_SUBPATH
        default_out = (
            _REPO_ROOT / "results" / "blind_thirdparty_setD_moe_v3_2_decision2.json"
            if args.s1_backend == "gemini_decision_2"
            else _REPO_ROOT / "results" / "blind_thirdparty_setD_moe_v3_2.json"
        )
    elif args.exercise_set == "setC":
        default_suite = SET_C_EXERCISES
        default_data = SET_C_DATA_DIR
        source_repo_url = SOURCE_REPO_URL
        source_subpath = SOURCE_SUBPATH
        default_out = _REPO_ROOT / "results" / "blind_thirdparty_setC_moe_v3_1.json"
    elif args.exercise_set == "setB":
        default_suite = SET_B_EXERCISES
        default_data = SET_B_DATA_DIR
        source_repo_url = SOURCE_REPO_URL
        source_subpath = SOURCE_SUBPATH
        default_out = _REPO_ROOT / "results" / "blind_thirdparty_setB_moe_v3.json"
    else:
        default_suite = DEFAULT_EXERCISES
        default_data = DEFAULT_DATA_DIR
        source_repo_url = SOURCE_REPO_URL
        source_subpath = SOURCE_SUBPATH
        default_out = _REPO_ROOT / "results" / "blind_thirdparty_coding_moe.json"
    data_dir = Path(args.data_dir or default_data).resolve()
    pytest_bin = Path(args.pytest_bin).resolve()
    if not pytest_bin.exists():
        raise FileNotFoundError(f"pytest binary not found at {pytest_bin}")

    sha_file = data_dir / "SOURCE_COMMIT_SHA.txt"
    source_commit_sha = sha_file.read_text(encoding="utf-8").strip() if sha_file.exists() else "unknown"

    spec_map = {e.slug: e for e in default_suite}
    if args.exercises.strip():
        exercises = [spec_map[s.strip()] for s in args.exercises.split(",") if s.strip()]
    else:
        exercises = list(default_suite)

    s1_health_before = _check_s1_health(args.s1_backend, args.s1_url, live_ping=True)
    print(
        f"[blind] System 1 ({args.s1_backend}) BEFORE: {json.dumps(s1_health_before)}",
        flush=True,
    )
    print(
        f"[blind] Starting COLD ONE-SHOT 3rd-party benchmark ({args.exercise_set}): {len(exercises)} Aider Polyglot Python exercises "
        f"(SHA {source_commit_sha[:12]}) | model={args.model} | s1_backend={args.s1_backend} | max_turns={args.max_turns} | "
        f"max_tokens={args.max_tokens} | llm_timeout={args.llm_timeout}s | temp=0.0",
        flush=True,
    )

    out_path = Path(args.output or default_out).resolve()
    state_root = _REPO_ROOT / "results" / "run_state" / f"blind_thirdparty_moe_{args.exercise_set}"
    if state_root.exists():
        shutil.rmtree(state_root)
    state_root.mkdir(parents=True, exist_ok=True)

    # Record git status of src/harness to prove zero modifications
    harness_diff = subprocess.run(
        ["git", "status", "--porcelain", "src/harness"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    ).stdout.strip()
    if args.require_frozen and harness_diff:
        raise RuntimeError(f"src/harness is NOT frozen! Uncommitted changes:\n{harness_diff}")
    harness_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    ).stdout.strip()

    mswea_results: list[dict[str, Any]] = []
    ours_results: list[dict[str, Any]] = []
    t_bench_start = time.perf_counter()

    for idx, spec in enumerate(exercises, start=1):
        prompt = _build_exercise_prompt(spec, data_dir)
        print(
            f"\n[blind] === Exercise {idx}/{len(exercises)}: {spec.slug} "
            f"(tier={spec.difficulty_tier}, exercism_diff={spec.exercism_difficulty}) ===",
            flush=True,
        )

        print(f"  [1/2] mini-swe-agent v{MSWEA_VERSION} ...", flush=True)
        r_ms = run_mini_swe_agent_exercise(
            spec=spec,
            prompt=prompt,
            data_dir=data_dir,
            pytest_bin=pytest_bin,
            model=args.model,
            llm_base_url=args.llm_base_url,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            command_timeout_s=args.command_timeout,
            llm_timeout_s=args.llm_timeout,
            state_root=state_root,
        )
        mswea_results.append(r_ms)
        gd_ms = r_ms["grade_details"]
        print(
            f"        -> passed={r_ms['passed']} ({gd_ms.get('tests_passed', 0)}/{gd_ms.get('tests_total', 0)}) "
            f"turns={r_ms['turns']} ptok={r_ms['prompt_tokens']} ctok={r_ms['completion_tokens']} "
            f"cached={r_ms['cached_prompt_tokens_pct']:.1f}% peak={r_ms['peak_context_tokens']} "
            f"wall={r_ms['wall_seconds']:.1f}s status={r_ms['status']}",
            flush=True,
        )

        print(
            f"  [2/2] local-system1-harness (FROZEN v4 full_trio, s1_backend={args.s1_backend}) ...",
            flush=True,
        )
        r_ours = run_local_system1_exercise(
            spec=spec,
            prompt=prompt,
            data_dir=data_dir,
            pytest_bin=pytest_bin,
            model=args.model,
            llm_base_url=args.llm_base_url,
            s1_url=args.s1_url,
            s1_backend=args.s1_backend,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            command_timeout_s=args.command_timeout,
            llm_timeout_s=args.llm_timeout,
            use_bwrap=not args.no_bwrap,
            safety_threshold=args.safety_threshold,
            loop_threshold=args.loop_threshold,
            state_root=state_root,
        )
        ours_results.append(r_ours)
        gd_o = r_ours["grade_details"]
        print(
            f"        -> passed={r_ours['passed']} ({gd_o.get('tests_passed', 0)}/{gd_o.get('tests_total', 0)}) "
            f"turns={r_ours['turns']} ptok={r_ours['prompt_tokens']} ctok={r_ours['completion_tokens']} "
            f"cached={r_ours['cached_prompt_tokens_pct']:.1f}% peak={r_ours['peak_context_tokens']} "
            f"wall={r_ours['wall_seconds']:.1f}s fmt_err={r_ours['format_errors']} blocks={r_ours['safety_blocks']} "
            f"nudges={r_ours['loop_nudges']} cp_rest={r_ours['checkpoint_restores']} "
            f"critic_rej={r_ours['submit_critic_rejections']} pivots={r_ours['branch_pivots']} status={r_ours['status']}",
            flush=True,
        )

        is_last = idx == len(exercises)
        s1_health_mid = _check_s1_health(
            args.s1_backend,
            args.s1_url,
            live_ping=(args.s1_backend == "laya" or is_last),
        )
        s1_desc = (
            "live gemini-decision-2 (/v1beta/decisions)"
            if args.s1_backend == "gemini_decision_2"
            else f"live CUDA Laya ({args.s1_url})"
        )
        checkpoint = {
            "metadata": {
                "timestamp_utc": _utc_now_iso(),
                "benchmark_type": "100% blind, zero-tuning, third-party coding benchmark (cold one-shot)",
                "source_repo": source_repo_url,
                "source_subpath": source_subpath,
                "source_commit_sha": source_commit_sha,
                "exercises": [
                    {
                        "slug": e.slug,
                        "difficulty_tier": e.difficulty_tier,
                        "exercism_difficulty": e.exercism_difficulty,
                        "solution_file": e.solution_file,
                        "test_file": e.test_file,
                        "extra_test_files": list(e.extra_test_files),
                    }
                    for e in exercises
                ],
                "model": args.model,
                "llm_base_url": args.llm_base_url,
                "s1_backend": args.s1_backend,
                "s1_url": args.s1_url if args.s1_backend == "laya" else "https://generativelanguage.googleapis.com/v1beta/decisions",
                "temperature": 0.0,
                "max_tokens": args.max_tokens,
                "max_turns": args.max_turns,
                "command_timeout_s": args.command_timeout,
                "llm_timeout_s": args.llm_timeout,
                "use_bwrap": not args.no_bwrap,
                "safety_threshold": args.safety_threshold,
                "loop_threshold": args.loop_threshold,
                "harness_git_commit": harness_commit,
                "src_harness_git_status": harness_diff or "CLEAN (FROZEN)",
                "mini_swe_agent_version": MSWEA_VERSION,
                "mini_swe_agent_config": "default.yaml (LitellmTextbasedModel + DefaultAgent + LocalEnvironment)",
                "local_system1_config": (
                    f"FROZEN v4 arm=full_trio, s1_backend={args.s1_backend}, pure_single_tool=True, "
                    f"text_based_bash=True, strict_single_bash_block=True, semantic_loop_detection=False, "
                    f"enable_workspace_snapshot=True, enable_checkpointing=True, enable_submit_critic=True, "
                    f"enable_branch_pivot=True, tree_activate_tokens=10000, max_inline_chars=8000, "
                    f"workspace_rw=True, enable_s1_prompt_hint=False, system_prompt_extra='', {s1_desc}"
                ),
                "completed_tasks": idx,
                "total_bench_wall_seconds": round(time.perf_counter() - t_bench_start, 2),
                "s1_health_before": s1_health_before,
                "s1_health_after": s1_health_mid,
            },
            "summary": {
                "mini_swe_agent": _summarize(mswea_results),
                "local_system1_harness": _summarize(ours_results),
            },
            "per_task": [
                {
                    "task_id": e.slug,
                    "difficulty_tier": e.difficulty_tier,
                    "exercism_difficulty": e.exercism_difficulty,
                    "mini_swe_agent": r_m,
                    "local_system1_harness": r_o,
                }
                for e, r_m, r_o in zip(exercises[:idx], mswea_results, ours_results)
            ],
        }
        _write_json(out_path, checkpoint)

    print(f"\n[blind] Completed all {len(exercises)} exercises in {time.perf_counter() - t_bench_start:.1f}s -> {out_path}")
    s_ms = _summarize(mswea_results)
    s_o = _summarize(ours_results)
    print(
        f"  mini-swe-agent v{MSWEA_VERSION} | Pass={s_ms['passed_count']}/{s_ms['tasks_total']} ({s_ms['pass_rate_pct']:.1f}%) "
        f"| UnitTests={s_ms['unit_tests_passed']}/{s_ms['unit_tests_total']} | MeanTurns={s_ms['mean_turns']:.2f} "
        f"| PTok={s_ms['total_prompt_tokens']} | CTok={s_ms['total_completion_tokens']} "
        f"| Cached={s_ms['cached_prompt_tokens_pct']:.1f}% | PeakCtx={s_ms['peak_context_tokens_max']} "
        f"| Wall={s_ms['total_wall_seconds']:.1f}s"
    )
    print(
        f"  local-system1-harness  | Pass={s_o['passed_count']}/{s_o['tasks_total']} ({s_o['pass_rate_pct']:.1f}%) "
        f"| UnitTests={s_o['unit_tests_passed']}/{s_o['unit_tests_total']} | MeanTurns={s_o['mean_turns']:.2f} "
        f"| PTok={s_o['total_prompt_tokens']} | CTok={s_o['total_completion_tokens']} "
        f"| Cached={s_o['cached_prompt_tokens_pct']:.1f}% | PeakCtx={s_o['peak_context_tokens_max']} "
        f"| Wall={s_o['total_wall_seconds']:.1f}s | Blocks={s_o['total_safety_blocks']} | Nudges={s_o['total_loop_nudges']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
