"""1-tool sandboxed `bash` Code Mode executor with bubblewrap (`bwrap`) isolation,
System 1 safety gating, command timeouts, and lossless `tool_blobs` offloading.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import IO, Any

from .system1 import SafetyVerdict, System1Client, check_hard_safety_rules
from .tree_memory import TreeMemory


DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024 * 1024  # 4 MiB per stream (stdout / stderr)
DEFAULT_TMPFS_SIZE_BYTES = 256 * 1024 * 1024  # 256 MiB bounded /tmp inside bwrap

# Flags that MUST be supported for bwrap to count as usable (fail closed otherwise).
_BWRAP_REQUIRED_FLAGS: tuple[str, ...] = ("--unshare-pid", "--unshare-net", "--die-with-parent", "--new-session")
# Optional hardening flags, individually probed so unsupported kernels degrade safely.
_BWRAP_OPTIONAL_FLAGS: tuple[tuple[str, ...], ...] = (
    ("--unshare-ipc",),
    ("--unshare-uts",),
    ("--cap-drop", "ALL"),
)
_BWRAP_PROBE_CACHE: dict[str, tuple[str | None, frozenset[str], str]] = {}
_BWRAP_PROBE_LOCK = threading.Lock()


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


def _probe_base_argv(bwrap_bin: str) -> list[str]:
    cmd = [bwrap_bin]
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64"):
        if os.path.exists(sys_dir):
            cmd.extend(["--ro-bind", sys_dir, sys_dir])
    cmd.extend(["--proc", "/proc", "--dev", "/dev"])
    return cmd


def _run_probe(argv: list[str]) -> bool:
    try:
        proc = subprocess.run(argv, capture_output=True, timeout=5, stdin=subprocess.DEVNULL)
        return proc.returncode == 0
    except Exception:
        return False


def _probe_bwrap(bwrap_bin: str | None = None) -> tuple[str | None, frozenset[str], str]:
    """Probe `bwrap` usability and which hardening flags this kernel/bwrap supports.

    Returns `(bwrap_path_or_None, supported_optional_flags, reason)`. The required isolation set
    (`--unshare-pid --unshare-net --die-with-parent --new-session`) must work or bwrap is reported
    unusable. Optional flags (`--unshare-ipc`, `--unshare-uts`, `--cap-drop ALL`, tmpfs `--size`)
    are probed one by one and silently omitted when unsupported. Results are cached per binary.
    """
    bin_path = bwrap_bin or shutil.which("bwrap")
    if not bin_path:
        return None, frozenset(), "bwrap binary not found on PATH"
    with _BWRAP_PROBE_LOCK:
        cached = _BWRAP_PROBE_CACHE.get(bin_path)
        if cached is not None:
            return cached
        base = _probe_base_argv(bin_path)
        required = list(_BWRAP_REQUIRED_FLAGS)
        if not _run_probe(base + ["--tmpfs", "/tmp"] + required + ["/bin/true"]):
            result: tuple[str | None, frozenset[str], str] = (
                None,
                frozenset(),
                f"bwrap probe failed with required flags {required} (user namespaces disabled?)",
            )
            _BWRAP_PROBE_CACHE[bin_path] = result
            return result
        supported: set[str] = set()
        for flag_group in _BWRAP_OPTIONAL_FLAGS:
            if _run_probe(base + ["--tmpfs", "/tmp"] + required + list(flag_group) + ["/bin/true"]):
                supported.add(flag_group[0])
        if _run_probe(base + ["--size", str(DEFAULT_TMPFS_SIZE_BYTES), "--tmpfs", "/tmp"] + required + ["/bin/true"]):
            supported.add("--size")
        result = (bin_path, frozenset(supported), "ok")
        _BWRAP_PROBE_CACHE[bin_path] = result
        return result


def _check_bwrap_usable() -> str | None:
    """Backward-compatible helper: return the usable bwrap path or None."""
    return _probe_bwrap()[0]


class _BoundedReader(threading.Thread):
    """Drain a pipe fully while retaining at most `limit` bytes (prevents `yes` OOMing the host)."""

    def __init__(self, stream: IO[bytes], limit: int) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.limit = max(0, int(limit))
        self.chunks: list[bytes] = []
        self.kept = 0
        self.dropped = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self.stream.read(65536)
                if not chunk:
                    break
                room = self.limit - self.kept
                if room > 0:
                    keep = chunk[:room]
                    self.chunks.append(keep)
                    self.kept += len(keep)
                    self.dropped += len(chunk) - len(keep)
                else:
                    self.dropped += len(chunk)
        except (OSError, ValueError):
            pass

    def text(self) -> str:
        out = b"".join(self.chunks).decode("utf-8", errors="replace")
        if self.dropped:
            out += f"\n[OUTPUT TRUNCATED: {self.dropped} bytes dropped beyond {self.limit}-byte capture cap]"
        return out


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


class BashSandbox:
    """Sandboxed 1-tool `bash` Code Mode executor."""

    def __init__(
        self,
        workspace_dir: str | Path,
        workspace_rw: bool = False,
        scratch_dir: str | Path | None = None,
        timeout_s: float = 30.0,
        max_inline_chars: int = 8000,
        use_bwrap: bool = True,
        allow_loopback_s1: bool = False,
        s1_url: str | None = "http://127.0.0.1:8797",
        system1: System1Client | None = None,
        memory: TreeMemory | None = None,
        offload_blobs: bool = True,
        safety_threshold: float = 0.72,
        extra_ro_binds: list[str | Path] | None = None,
        single_tool_memory_cli: bool = False,
        contract_pages_json: str | Path | None = None,
        allow_unsandboxed_fallback: bool = False,
        allow_host_network: bool = False,
        s1_unix_socket: str | Path | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        tmpfs_size_bytes: int = DEFAULT_TMPFS_SIZE_BYTES,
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
        self.s1_url = s1_url or "http://127.0.0.1:8797"
        self.system1 = system1
        self.memory = memory
        self.offload_blobs = offload_blobs
        self.safety_threshold = safety_threshold
        self.extra_ro_binds = [Path(p).resolve() for p in (extra_ro_binds or [])]
        self.single_tool_memory_cli = bool(single_tool_memory_cli)
        self.contract_pages_json = (
            Path(contract_pages_json).resolve() if contract_pages_json else None
        )
        self.allow_unsandboxed_fallback = bool(allow_unsandboxed_fallback)
        # Host networking is NEVER implied by allow_loopback_s1: `--unshare-net` stays on unless
        # the caller explicitly opts in. Local S1 can be reached via a bind-mounted Unix socket.
        self.allow_host_network = bool(allow_host_network)
        self.s1_unix_socket = Path(s1_unix_socket).resolve() if s1_unix_socket else None
        self.max_output_bytes = max(1024, int(max_output_bytes))
        self.tmpfs_size_bytes = max(1024 * 1024, int(tmpfs_size_bytes))

        self._bwrap_bin: str | None = None
        self._bwrap_flags: frozenset[str] = frozenset()
        self.bwrap_unavailable_reason: str | None = None
        if use_bwrap:
            bin_path, flags, reason = _probe_bwrap()
            if bin_path is None:
                self.bwrap_unavailable_reason = reason
                if not self.allow_unsandboxed_fallback:
                    raise RuntimeError(
                        f"bwrap sandbox requested (use_bwrap=True) but unavailable: {reason}. "
                        "Refusing to fall back to unsandboxed host execution. Install bubblewrap / enable "
                        "user namespaces, or explicitly pass use_bwrap=False or "
                        "allow_unsandboxed_fallback=True to accept host execution."
                    )
            else:
                self._bwrap_bin = bin_path
                self._bwrap_flags = flags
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
            if self.s1_unix_socket is not None:
                env["HARNESS_S1_UNIX_SOCKET"] = str(self.s1_unix_socket)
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

        argv.extend(["--proc", "/proc", "--dev", "/dev"])
        if "--size" in self._bwrap_flags:
            argv.extend(["--size", str(self.tmpfs_size_bytes)])
        argv.extend(["--tmpfs", "/tmp"])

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

        # Expose TreeMemory SQLite DB read-only for `python3 -m harness.memory_cli`. WAL sidecar files
        # (left 0-byte after the TRUNCATE checkpoint) are bound read-only too so a strict `mode=ro`
        # reader works without any `immutable=1` fallback.
        if self._memory_db_path is not None and self._memory_db_path.exists():
            mem_str = str(self._memory_db_path)
            argv.extend(["--ro-bind", mem_str, mem_str])
            for suffix in ("-wal", "-shm"):
                side = Path(mem_str + suffix)
                if side.exists() and not side.is_symlink():
                    argv.extend(["--ro-bind", str(side), str(side)])

        # Expose contract_pages.json read-only if outside workspace
        if self.contract_pages_json is not None and self.contract_pages_json.exists():
            cp_str = str(self.contract_pages_json)
            if not self.contract_pages_json.is_relative_to(self.workspace_dir):
                argv.extend(["--ro-bind", cp_str, cp_str])

        for extra in self.extra_ro_binds:
            if extra.exists():
                argv.extend(["--ro-bind", str(extra), str(extra)])

        # Local System 1 over a bind-mounted Unix domain socket: no host networking required
        if self.s1_unix_socket is not None and self.s1_unix_socket.exists():
            sock_str = str(self.s1_unix_socket)
            argv.extend(["--ro-bind", sock_str, sock_str])

        argv.extend(["--unshare-pid", "--die-with-parent", "--new-session"])
        for flag in ("--unshare-ipc", "--unshare-uts"):
            if flag in self._bwrap_flags:
                argv.append(flag)
        if "--cap-drop" in self._bwrap_flags:
            argv.extend(["--cap-drop", "ALL"])
        if not self.allow_host_network:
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

    def _execute(self, argv: list[str], cwd: str | None, env: dict[str, str]) -> tuple[int, str, str]:
        """Run `argv` with stdin=/dev/null, bounded output capture, and process-group timeout reaping."""
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        out_reader = _BoundedReader(proc.stdout, self.max_output_bytes)
        err_reader = _BoundedReader(proc.stderr, self.max_output_bytes)
        out_reader.start()
        err_reader.start()
        timed_out = False
        try:
            exit_code = proc.wait(timeout=self.timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            # Kill the whole session/process group so backgrounded grandchildren are reaped too
            # (inside bwrap, killing bwrap tears down the PID namespace via --die-with-parent).
            _kill_process_group(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            exit_code = 124
        finally:
            if proc.poll() is None:
                _kill_process_group(proc)
        # If backgrounded stragglers still hold the pipes open (e.g. `sleep 999 &` on the unsandboxed
        # path), they are still members of the session's process group (so its pgid cannot have been
        # recycled): sweep the group, then finish draining.
        out_reader.join(timeout=0.5)
        err_reader.join(timeout=0.5)
        if out_reader.is_alive() or err_reader.is_alive():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        out_reader.join(timeout=5)
        err_reader.join(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError:
                pass
        stdout = out_reader.text()
        stderr = err_reader.text()
        if timed_out:
            stderr = f"{stderr}\n[TIMEOUT after {self.timeout_s:.1f}s]".strip()
        return int(exit_code), stdout, stderr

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
        if self.use_bwrap and not used_bwrap and not self.allow_unsandboxed_fallback:
            # Defence in depth: never silently execute on the host when a sandbox was requested
            raise RuntimeError("bwrap sandbox requested but unavailable; refusing unsandboxed execution")
        if used_bwrap:
            argv = self._build_bwrap_argv(command)
            cwd = None
        else:
            argv = ["/bin/bash", "--noprofile", "--norc", "-c", command]
            cwd = str(self.workspace_dir)

        exit_code, stdout, stderr = self._execute(argv, cwd=cwd, env=env)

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
