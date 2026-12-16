"""1-tool sandboxed `bash` Code Mode executor with bubblewrap (`bwrap`) isolation,
System 1 safety gating, command timeouts, and lossless `tool_blobs` offloading.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

from .system1 import SafetyVerdict, System1Client, check_hard_safety_rules
from .tree_memory import TreeMemory


@dataclass
class ExecResult:
    allowed: bool
    exit_code: int
    stdout: str
    stderr: str
    inline_output: str
    truncated: bool
    blob_id: str | None
    total_bytes: int
    total_lines: int
    elapsed_ms: float
    used_bwrap: bool
    safety_verdict: SafetyVerdict | None
    command: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "exit_code": self.exit_code,
            "inline_output": self.inline_output,
            "truncated": self.truncated,
            "blob_id": self.blob_id,
            "total_bytes": self.total_bytes,
            "total_lines": self.total_lines,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "used_bwrap": self.used_bwrap,
            "safety_risk_prob": self.safety_verdict.risk_prob if self.safety_verdict else None,
            "safety_reason": self.safety_verdict.reason if self.safety_verdict else None,
            "command": self.command,
        }


def _check_bwrap_usable() -> str | None:
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        return None
    try:
        cmd = [bwrap_bin]
        for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
            if os.path.exists(sys_dir):
                cmd.extend(["--ro-bind", sys_dir, sys_dir])
        cmd.extend(["--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev", "--unshare-pid", "/bin/true"])
        proc = subprocess.run(cmd, capture_output=True, timeout=5)
        return bwrap_bin if proc.returncode == 0 else None
    except Exception:
        return None


class BashSandbox:
    """Sandboxed 1-tool `bash` Code Mode executor."""

    def __init__(
        self,
        workspace_dir: str | Path,
        workspace_rw: bool = False,
        scratch_dir: str | Path | None = None,
        timeout_s: float = 30.0,
        max_inline_chars: int = 2000,
        use_bwrap: bool = True,
        allow_loopback_s1: bool = False,
        s1_url: str = "http://127.0.0.1:8797",
        system1: System1Client | None = None,
        memory: TreeMemory | None = None,
        offload_blobs: bool = True,
        safety_threshold: float = 0.72,
        extra_ro_binds: list[str | Path] | None = None,
        single_tool_memory_cli: bool = False,
        contract_pages_json: str | Path | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.workspace_rw = workspace_rw
        self.scratch_dir = Path(scratch_dir).resolve() if scratch_dir else None
        if self.scratch_dir:
            self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_s = float(timeout_s)
        self.max_inline_chars = max(200, int(max_inline_chars))
        self.use_bwrap = use_bwrap
        self.allow_loopback_s1 = allow_loopback_s1
        self.s1_url = s1_url
        self.system1 = system1
        self.memory = memory
        self.offload_blobs = offload_blobs
        self.safety_threshold = safety_threshold
        self.extra_ro_binds = [Path(p).resolve() for p in (extra_ro_binds or [])]
        self.single_tool_memory_cli = bool(single_tool_memory_cli)
        self.contract_pages_json = (
            Path(contract_pages_json).resolve() if contract_pages_json else None
        )

        self._bwrap_bin = _check_bwrap_usable() if use_bwrap else None
        self.safety_log: list[dict[str, Any]] = []

        # Package `src` directory so `python3 -m harness.s1_cli` / `harness.memory_cli` work inside bwrap
        self._harness_src_dir = Path(__file__).resolve().parent.parent
        self._memory_db_path: Path | None = (
            Path(self.memory.db_path).resolve()
            if (self.memory is not None and self.memory.db_path != ":memory:")
            else None
        )

    @property
    def bwrap_available(self) -> bool:
        return self._bwrap_bin is not None

    def _run_safety_gate(self, command: str) -> SafetyVerdict:
        if self.system1 is not None:
            verdict = self.system1.safety_gate(command, threshold=self.safety_threshold)
        else:
            blocked, rule = check_hard_safety_rules(command)
            if blocked:
                verdict = SafetyVerdict(
                    allowed=False,
                    risk_prob=1.0,
                    reason=f"Blocked by deterministic hard-wall rule: {rule}",
                    hard_blocked=True,
                    rule_matched=rule,
                    backend="hard_wall",
                )
            else:
                verdict = SafetyVerdict(
                    allowed=True,
                    risk_prob=0.0,
                    reason="Hard-wall passed (System 1 gate disabled)",
                    hard_blocked=False,
                    backend="hard_wall",
                )

        self.safety_log.append(
            {
                "timestamp": time.time(),
                "command": command,
                "allowed": verdict.allowed,
                "risk_prob": verdict.risk_prob,
                "hard_blocked": verdict.hard_blocked,
                "rule_matched": verdict.rule_matched,
                "backend": verdict.backend,
                "reason": verdict.reason,
                "latency_ms": round(verdict.latency_ms, 2),
            }
        )
        return verdict

    def _build_env(self) -> dict[str, str]:
        env: dict[str, str] = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(self.scratch_dir) if self.scratch_dir else "/tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TMPDIR": "/tmp",
            "WORKSPACE": str(self.workspace_dir),
        }
        if self.scratch_dir:
            env["SCRATCH_DIR"] = str(self.scratch_dir)
        expose_src = (
            self.allow_loopback_s1
            or self.single_tool_memory_cli
            or self._memory_db_path is not None
        )
        if expose_src:
            env["PYTHONPATH"] = str(self._harness_src_dir)
        if self._memory_db_path is not None:
            env["HARNESS_MEMORY_DB"] = str(self._memory_db_path)
        if self.contract_pages_json is not None and self.contract_pages_json.exists():
            env["HARNESS_CONTRACT_PAGES"] = str(self.contract_pages_json)
        if self.allow_loopback_s1:
            env["HARNESS_S1_URL"] = self.s1_url
            env["LAYA_BASE_URL"] = self.s1_url
            # Allow direct loopback to Laya while steering any accidental external HTTP to a dead local port
            env["NO_PROXY"] = "127.0.0.1,localhost"
            env["no_proxy"] = "127.0.0.1,localhost"
            env["HTTP_PROXY"] = "http://127.0.0.1:1"
            env["HTTPS_PROXY"] = "http://127.0.0.1:1"
        return env

    def _build_bwrap_argv(self, command: str) -> list[str]:
        assert self._bwrap_bin is not None
        argv = [self._bwrap_bin]
        # System directories read-only
        for sys_dir in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"):
            if os.path.exists(sys_dir):
                argv.extend(["--ro-bind", sys_dir, sys_dir])

        argv.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

        # Workspace mount (ro or rw)
        ws_str = str(self.workspace_dir)
        argv.extend(["--bind" if self.workspace_rw else "--ro-bind", ws_str, ws_str])

        # Optional writable scratch directory
        if self.scratch_dir and self.scratch_dir != self.workspace_dir:
            sc_str = str(self.scratch_dir)
            argv.extend(["--bind", sc_str, sc_str])

        # Expose harness `src` read-only when System 1 or memory_cli is enabled
        expose_src = (
            self.allow_loopback_s1
            or self.single_tool_memory_cli
            or self._memory_db_path is not None
        )
        if expose_src and self._harness_src_dir.exists():
            src_str = str(self._harness_src_dir)
            if src_str != ws_str:
                argv.extend(["--ro-bind", src_str, src_str])

        # Expose TreeMemory SQLite DB read-only for `python3 -m harness.memory_cli`
        if self._memory_db_path is not None and self._memory_db_path.exists():
            mem_str = str(self._memory_db_path)
            argv.extend(["--ro-bind", mem_str, mem_str])

        # Expose contract_pages.json read-only if outside workspace
        if self.contract_pages_json is not None and self.contract_pages_json.exists():
            cp_str = str(self.contract_pages_json)
            if not cp_str.startswith(ws_str + os.sep) and cp_str != ws_str:
                argv.extend(["--ro-bind", cp_str, cp_str])

        for extra in self.extra_ro_binds:
            if extra.exists():
                argv.extend(["--ro-bind", str(extra), str(extra)])

        argv.extend(["--unshare-pid", "--die-with-parent"])
        if not self.allow_loopback_s1:
            argv.append("--unshare-net")

        # Non-login, non-interactive shell avoids /etc/profile `tty: ttyname error: No such device` stderr noise
        argv.extend(["--chdir", ws_str, "/bin/bash", "--noprofile", "--norc", "-c", command])
        return argv

    def _format_and_offload(
        self,
        command: str,
        exit_code: int,
        stdout: str,
        stderr: str,
        turn_id: int | None = None,
    ) -> tuple[str, bool, str | None, int, int]:
        parts: list[str] = [f"[exit_code={exit_code}]"]
        if stdout:
            parts.append(stdout.rstrip("\n"))
        if stderr:
            parts.append(f"[stderr]\n{stderr.rstrip(chr(10))}")
        combined = "\n".join(parts)
        total_bytes = len(combined.encode("utf-8", errors="replace"))
        total_lines = combined.count("\n") + (1 if combined else 0)

        # Allow explicit `harness.memory_cli` retrieval slices the same generous inline budget
        # as the legacy `expand` tool so expanding a blob never recursively re-offloads into a new blob.
        is_memory_cli = "harness.memory_cli" in command
        inline_limit = max(4000, self.max_inline_chars * 2) if is_memory_cli else self.max_inline_chars

        if len(combined) <= inline_limit:
            return combined, False, None, total_bytes, total_lines

        # Split cleanly into head + tail preview
        head_budget = int(inline_limit * 0.62)
        tail_budget = max(120, inline_limit - head_budget - 220)
        head = combined[:head_budget].rstrip()
        tail = combined[-tail_budget:].lstrip()

        if self.offload_blobs and self.memory is not None and not is_memory_cli:
            blob_meta = self.memory.store_blob(combined, command=command, turn_id=turn_id)
            blob_id = blob_meta["blob_id"]
            if self.single_tool_memory_cli:
                hint = (
                    f"Run `python3 -m harness.memory_cli expand --blob-id {blob_id} "
                    f"--start-line 1 --max-lines 80` for lossless retrieval"
                )
            else:
                hint = (
                    f'Call expand(blob_id="{blob_id}", start_line=1, max_lines=80) '
                    f"for lossless retrieval"
                )
            inline = (
                f"{head}\n\n"
                f"... [TRUNCATED: {total_bytes} bytes / {total_lines} lines stored verbatim in "
                f"blob_id={blob_id}. {hint}] ...\n\n"
                f"{tail}"
            )
            return inline, True, blob_id, total_bytes, total_lines

        inline = (
            f"{head}\n\n"
            f"... [TRUNCATED: {total_bytes} bytes / {total_lines} lines; omitted {len(combined) - len(head) - len(tail)} chars] ...\n\n"
            f"{tail}"
        )
        return inline, True, None, total_bytes, total_lines

    def run(self, command: str, turn_id: int | None = None) -> ExecResult:
        """Gate and execute `command` inside the sandbox."""
        t0 = time.perf_counter()
        verdict = self._run_safety_gate(command)
        if not verdict.allowed:
            msg = f"[SAFETY_BLOCKED] {verdict.reason}"
            return ExecResult(
                allowed=False,
                exit_code=126,
                stdout="",
                stderr=msg,
                inline_output=msg,
                truncated=False,
                blob_id=None,
                total_bytes=len(msg.encode("utf-8")),
                total_lines=1,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                used_bwrap=False,
                safety_verdict=verdict,
                command=command,
            )

        # Flush any pending TreeMemory WAL frames so read-only memory_cli inside bwrap sees all blobs/turns
        if self.memory is not None:
            self.memory.checkpoint()

        env = self._build_env()
        used_bwrap = self._bwrap_bin is not None
        if used_bwrap:
            argv = self._build_bwrap_argv(command)
            cwd = None
        else:
            argv = ["/bin/bash", "--noprofile", "--norc", "-c", command]
            cwd = str(self.workspace_dir)

        try:
            proc = subprocess.run(
                argv,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            exit_code = 124
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_raw = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            stderr = f"{stderr_raw}\n[TIMEOUT after {self.timeout_s:.1f}s]".strip()

        inline, truncated, blob_id, total_bytes, total_lines = self._format_and_offload(
            command=command,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            turn_id=turn_id,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecResult(
            allowed=True,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            inline_output=inline,
            truncated=truncated,
            blob_id=blob_id,
            total_bytes=total_bytes,
            total_lines=total_lines,
            elapsed_ms=elapsed_ms,
            used_bwrap=used_bwrap,
            safety_verdict=verdict,
            command=command,
        )
