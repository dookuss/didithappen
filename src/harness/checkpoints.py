"""General workspace snapshot, lightweight checkpointing, verification signal tracking,
and automatic anti-regression recovery.

All signals are derived strictly from files inside `workspace_dir` and outputs
directly observed from the agent's own shell commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import uuid
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .system1 import System1Client


_IGNORED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".cache",
        ".hypothesis",
    }
)
_IGNORED_SUFFIXES = (".pyc", ".pyo")
_DEFAULT_MAX_CHECKPOINT_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB safety guard
_DEFAULT_MAX_TOTAL_SNAPSHOT_BYTES = 256 * 1024 * 1024  # 256 MiB per-checkpoint cap
_COPY_CHUNK = 65536

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)


class CheckpointIntegrityError(RuntimeError):
    """Raised when a checkpoint snapshot is tampered with, unsafe, or fails SHA-256 verification."""


# ---------------------------------------------------------------------------
# Symlink-safe filesystem primitives (dir-fd + O_NOFOLLOW walks)
# ---------------------------------------------------------------------------


def _split_safe_rel(rel: str) -> tuple[str, ...]:
    """Validate a manifest-relative POSIX path and return its components."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise CheckpointIntegrityError(f"Invalid checkpoint path: {rel!r}")
    pp = PurePosixPath(rel)
    if pp.is_absolute():
        raise CheckpointIntegrityError(f"Absolute checkpoint path refused: {rel!r}")
    parts = tuple(pp.parts)
    if not parts or any(p in ("", ".", "..") for p in parts):
        raise CheckpointIntegrityError(f"Path traversal refused in checkpoint path: {rel!r}")
    return parts


def _open_dir_nofollow(root: Path, parts: tuple[str, ...], create: bool) -> int:
    """Open `root/parts...` as a directory fd, refusing ANY symlink component.

    Each component is opened relative to its parent fd with `O_NOFOLLOW | O_DIRECTORY`,
    so a symlinked (or swapped-in) directory component fails with ELOOP/ENOTDIR instead of
    being followed outside `root`.
    """
    fd = os.open(str(root), os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC)
    try:
        for part in parts:
            try:
                st = os.lstat(part, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, 0o755, dir_fd=fd)
                st = os.lstat(part, dir_fd=fd)
            if stat.S_ISLNK(st.st_mode):
                raise CheckpointIntegrityError(f"Refusing symlinked path component {part!r} under {root}")
            if not stat.S_ISDIR(st.st_mode):
                raise CheckpointIntegrityError(f"Path component {part!r} under {root} is not a directory")
            nfd = os.open(part, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = nfd
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_regular_file_nofollow(root: Path, rel: str) -> tuple[int, os.stat_result]:
    """Open `root/rel` read-only refusing symlinks anywhere in the path; returns `(fd, fstat)`."""
    parts = _split_safe_rel(rel)
    dfd = _open_dir_nofollow(root, parts[:-1], create=False)
    try:
        st = os.lstat(parts[-1], dir_fd=dfd)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise CheckpointIntegrityError(f"Refusing non-regular or symlinked file: {root}/{rel}")
        ffd = os.open(parts[-1], os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=dfd)
    finally:
        os.close(dfd)
    fst = os.fstat(ffd)
    if not stat.S_ISREG(fst.st_mode):
        os.close(ffd)
        raise CheckpointIntegrityError(f"Refusing non-regular file: {root}/{rel}")
    return ffd, fst


def _sha256_fd(fd: int) -> str:
    h = hashlib.sha256()
    while True:
        chunk = os.read(fd, _COPY_CHUNK)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def _write_file_atomic_nofollow(
    root: Path,
    rel: str,
    src_fd: int,
    mode: int,
    expected_sha256: str | None = None,
) -> str:
    """Copy bytes from `src_fd` to `root/rel` via a same-directory temp file + `os.replace()`.

    Every parent component is walked with `O_NOFOLLOW` (created when missing), a symlink at the
    destination is unlinked rather than followed, and the copied bytes are SHA-256 verified
    against `expected_sha256` BEFORE the atomic rename. Returns the SHA-256 of written bytes.
    """
    parts = _split_safe_rel(rel)
    root = Path(root)
    dfd = _open_dir_nofollow(root, parts[:-1], create=True)
    name = parts[-1]
    tmp_name = f".ckpt_tmp_{uuid.uuid4().hex}"
    try:
        # Defence in depth: the resolved parent must stay inside root
        parent_path = root.joinpath(*parts[:-1]) if len(parts) > 1 else root
        if not parent_path.resolve().is_relative_to(root.resolve()):
            raise CheckpointIntegrityError(f"Destination parent escapes root: {parent_path}")
        try:
            dst_st = os.lstat(name, dir_fd=dfd)
        except FileNotFoundError:
            dst_st = None
        if dst_st is not None:
            if stat.S_ISLNK(dst_st.st_mode):
                os.unlink(name, dir_fd=dfd)
            elif stat.S_ISDIR(dst_st.st_mode):
                raise CheckpointIntegrityError(f"Refusing to overwrite directory with file: {root}/{rel}")

        tfd = os.open(
            tmp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=dfd,
        )
        h = hashlib.sha256()
        try:
            os.lseek(src_fd, 0, os.SEEK_SET)
            while True:
                chunk = os.read(src_fd, _COPY_CHUNK)
                if not chunk:
                    break
                h.update(chunk)
                view = memoryview(chunk)
                while view:
                    written = os.write(tfd, view)
                    view = view[written:]
            os.fchmod(tfd, stat.S_IMODE(mode) & 0o777)
        finally:
            os.close(tfd)
        digest = h.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise CheckpointIntegrityError(
                f"SHA-256 mismatch restoring {rel!r}: expected {expected_sha256[:12]}..., got {digest[:12]}..."
            )
        os.replace(tmp_name, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        tmp_name = ""
        return digest
    finally:
        if tmp_name:
            try:
                os.unlink(tmp_name, dir_fd=dfd)
            except OSError:
                pass
        os.close(dfd)


def _unlink_nofollow(root: Path, rel: str) -> bool:
    """Unlink `root/rel` (file or symlink itself) without following symlinked parents."""
    try:
        parts = _split_safe_rel(rel)
        dfd = _open_dir_nofollow(Path(root), parts[:-1], create=False)
    except (OSError, CheckpointIntegrityError):
        return False
    try:
        st = os.lstat(parts[-1], dir_fd=dfd)
        if stat.S_ISDIR(st.st_mode):
            return False
        os.unlink(parts[-1], dir_fd=dfd)
        return True
    except OSError:
        return False
    finally:
        os.close(dfd)


def _is_ignored_dir(name: str) -> bool:
    if name in _IGNORED_DIRS:
        return True
    if name.startswith(".venv"):
        return True
    # Skip hidden dot-dirs other than `.docs`
    if name.startswith(".") and name != ".docs":
        return True
    return False


def _is_ignored_file(name: str) -> bool:
    low = name.lower()
    if low == ".ds_store":
        return True
    if any(low.endswith(suf) for suf in _IGNORED_SUFFIXES):
        return True
    return False


def iter_workspace_files(
    workspace_dir: str | Path,
    max_file_bytes: int | None = None,
) -> list[tuple[str, Path, int]]:
    """Return sorted `(rel_posix_path, abs_path, byte_size)` for non-ignored files in workspace."""
    root = Path(workspace_dir).resolve()
    if not root.exists():
        return []
    entries: list[tuple[str, Path, int]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        cur_dir = Path(dirpath)
        for fname in sorted(filenames):
            if _is_ignored_file(fname):
                continue
            fpath = cur_dir / fname
            if fpath.is_symlink() or not fpath.is_file():
                continue
            try:
                size = fpath.stat().st_size
            except OSError:
                continue
            if max_file_bytes is not None and size > max_file_bytes:
                continue
            rel = fpath.relative_to(root).as_posix()
            entries.append((rel, fpath, size))
    entries.sort(key=lambda item: item[0])
    return entries


def build_workspace_snapshot(
    workspace_dir: str | Path,
    max_files: int = 40,
) -> str:
    """Build a compact deterministic `[Workspace files]` listing with byte sizes."""
    entries = iter_workspace_files(workspace_dir)
    if not entries:
        return ""
    cap = max(1, int(max_files))
    lines = ["[Workspace files]"]
    for rel, _abs_path, size in entries[:cap]:
        lines.append(f"- {rel} ({size:,} B)")
    if len(entries) > cap:
        lines.append(f"... (+{len(entries) - cap} more files)")
    return "\n".join(lines)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_workspace_manifest(
    workspace_dir: str | Path,
    max_file_bytes: int = _DEFAULT_MAX_CHECKPOINT_FILE_BYTES,
) -> dict[str, str]:
    """Compute `{rel_posix_path: sha256}` for all tracked workspace files."""
    manifest: dict[str, str] = {}
    for rel, fpath, _size in iter_workspace_files(workspace_dir, max_file_bytes=max_file_bytes):
        try:
            manifest[rel] = _sha256_file(fpath)
        except OSError:
            continue
    return manifest


# ---------------------------------------------------------------------------
# General Verification Signal Parsing
# ---------------------------------------------------------------------------

_RE_RAN_TESTS = re.compile(r"\bRan\s+(\d+)\s+tests?\b", re.IGNORECASE)
_RE_STDLIB_OK = re.compile(r"(?m)^\s*OK(?:\s*\([^)]*\))?\s*$")
_RE_STDLIB_FAILED = re.compile(r"(?m)^\s*FAILED\s*\(([^)]+)\)\s*$")
_RE_COUNT_FAILURES = re.compile(r"\bfailures?\s*=\s*(\d+)", re.IGNORECASE)
_RE_COUNT_ERRORS = re.compile(r"\berrors?\s*=\s*(\d+)", re.IGNORECASE)
_RE_COUNT_PASSED = re.compile(r"\b(\d+)\s+(?:passed|passing)\b", re.IGNORECASE)
_RE_COUNT_FAILED = re.compile(r"\b(\d+)\s+(?:failed|failing)\b", re.IGNORECASE)
_RE_COUNT_ERR_WORDS = re.compile(r"\b(\d+)\s+errors?\b", re.IGNORECASE)
_RE_RUST_TEST_RESULT = re.compile(
    r"test result:\s*(ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed;",
    re.IGNORECASE,
)
_RE_ERROR_MARKERS = re.compile(
    r"(?:Traceback \(most recent call last\)|AssertionError|SyntaxError|IndentationError|"
    r"ImportError|ModuleNotFoundError|NameError|TypeError|ValueError|AttributeError|"
    r"RuntimeError|FAILED\b|ERRORS?!\b|compilation failed|error\[E\d+\])"
)
# Real test runners / checkers ONLY. Bare POSIX `test` / `[ ... ]` (e.g. `test -f out.txt`) is a file
# predicate, never a test suite, and must not be classified as a passing verification.
_RE_VERIFY_CMD = re.compile(
    r"(?i)(?:^|[;&|(]\s*)"
    r"(?:(?:timeout\s+\S+|time|nice|env(?:\s+[A-Za-z_][A-Za-z0-9_]*=\S*)+|[A-Za-z_][A-Za-z0-9_]*=\S*)\s+)*"
    r"(?:"
    r"python[0-9.]*\s+(?:-[A-Za-z]+\s+)*(?:"
    r"-m\s+(?:pytest|unittest|doctest|nose2?|tox|nox)\b|"
    r"-m\s+[\w.]*tests?[\w.]*\b|"
    r"-c\s+.*?\bassert\b|"
    r"\S*test\S*\.py\b)|"
    r"(?:py\.test|pytest|tox|nox|nose2)\b|"
    r"(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?test\b|"
    r"(?:cargo|go|make|mvn|gradle|\./gradlew|dotnet|mix|deno|swift|zig)\s+test\b|"
    r"ctest\b|"
    r"(?:npx\s+|bunx\s+)?(?:jest|vitest|mocha|rspec|phpunit|ava|tap)\b|"
    r"node\s+--test\b|"
    r"(?:bash\s+|sh\s+)?(?:\./|[\w.-]+/)+[\w.-]*tests?[\w.-]*\.(?:sh|py|js)\b|"
    r"(?:bash|sh)\s+[\w.-]*tests?[\w.-]*\.sh\b|"
    r"ruff\s+check\b|mypy\b|flake8\b|pyright\b|tsc\b|gcc\b|g\+\+\b|clang\b|rustc\b)"
)
_RE_NON_VERIFY_ONLY = re.compile(
    r"(?i)^\s*(?:ls|cat|head|tail|wc|pwd|echo|printf|find|grep|rg|sed|awk|mkdir|rm|cp|mv|touch|stat|file)\b"
)


@dataclass(frozen=True)
class VerificationSignal:
    """Structured verification progress extracted strictly from agent command output."""

    is_verification: bool
    passed_count: int
    failed_count: int
    clean_pass: bool
    exit_code: int
    tier: int  # 3=counted clean pass, 2=counted partial pass, 1=uncounted clean verify, 0=failed verify
    ambiguous: bool = False
    s1_score: float | None = None
    summary: str = ""

    @property
    def rank_tuple(self) -> tuple[int, int, int, float]:
        """Higher tuple means strictly better verified state."""
        return (
            self.tier,
            self.passed_count,
            -self.failed_count,
            round(self.s1_score if self.s1_score is not None else 0.0, 4),
        )

    def with_s1_score(self, score: float) -> "VerificationSignal":
        return VerificationSignal(
            is_verification=self.is_verification,
            passed_count=self.passed_count,
            failed_count=self.failed_count,
            clean_pass=self.clean_pass,
            exit_code=self.exit_code,
            tier=self.tier,
            ambiguous=self.ambiguous,
            s1_score=round(float(score), 4),
            summary=self.summary,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_verification": self.is_verification,
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "clean_pass": self.clean_pass,
            "exit_code": self.exit_code,
            "tier": self.tier,
            "ambiguous": self.ambiguous,
            "s1_score": self.s1_score,
            "rank_tuple": list(self.rank_tuple),
            "summary": self.summary,
        }


def _strip_sentinel_tail(command: str) -> str:
    """Remove trailing completion-sentinel echo when classifying a command."""
    return re.sub(
        r"\s*(?:&&|;)\s*echo\s+['\"]?COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT['\"]?\s*$",
        "",
        (command or "").strip(),
    ).strip()


def _command_has_verifier(cmd_clean: str) -> bool:
    """Return True if any non-trivial sub-command invokes a test/check/assertion runner."""
    segments = re.split(r"(?:&&|\|\||\n)", cmd_clean or "")
    for seg in segments:
        s = seg.strip()
        if not s or _RE_NON_VERIFY_ONLY.match(s):
            continue
        if _RE_VERIFY_CMD.search(s):
            return True
    return False


def _command_is_all_non_verify(cmd_clean: str) -> bool:
    """Return True only when every sub-command is a simple inspection/file utility."""
    segments = [seg.strip() for seg in re.split(r"(?:&&|\|\||\n)", cmd_clean or "") if seg.strip()]
    if not segments:
        return True
    return all(bool(_RE_NON_VERIFY_ONLY.match(s)) for s in segments)


def parse_verification_signal(
    command: str,
    exit_code: int,
    stdout: str,
    stderr: str,
) -> VerificationSignal | None:
    """Parse general verification/test signals from an executed command's own output.

    Returns `None` for non-verification commands (e.g. `ls`, `cat`, file writes).
    """
    cmd_clean = _strip_sentinel_tail(command)
    combined = "\n".join(part for part in (stdout or "", stderr or "") if part).strip()
    tail_lines = combined.splitlines()[-25:] if combined else []
    tail_text = "\n".join(tail_lines)

    # 1. Rust-style: `test result: ok. 12 passed; 0 failed;`
    m_rust = _RE_RUST_TEST_RESULT.search(tail_text)
    if m_rust:
        status_word = m_rust.group(1).lower()
        passed = int(m_rust.group(2))
        failed = int(m_rust.group(3))
        clean = exit_code == 0 and status_word == "ok" and failed == 0 and passed > 0
        tier = 3 if clean else (2 if passed > 0 else 0)
        return VerificationSignal(
            is_verification=True,
            passed_count=passed,
            failed_count=failed,
            clean_pass=clean,
            exit_code=exit_code,
            tier=tier,
            ambiguous=False,
            summary=f"{passed} passed, {failed} failed (rc={exit_code})",
        )

    # 2. Standard `Ran K tests ...` + `OK` or `FAILED (failures=X, errors=Y)`
    m_ran = None
    for match in _RE_RAN_TESTS.finditer(tail_text):
        m_ran = match
    if m_ran is not None:
        ran_total = int(m_ran.group(1))
        after_ran = tail_text[m_ran.end() :]
        m_fail = _RE_STDLIB_FAILED.search(after_ran)
        m_ok = _RE_STDLIB_OK.search(after_ran)
        if m_fail:
            detail = m_fail.group(1)
            f_cnt = int(_RE_COUNT_FAILURES.search(detail).group(1)) if _RE_COUNT_FAILURES.search(detail) else 0
            e_cnt = int(_RE_COUNT_ERRORS.search(detail).group(1)) if _RE_COUNT_ERRORS.search(detail) else 0
            failed = max(1, f_cnt + e_cnt)
            passed = max(0, ran_total - failed)
            tier = 2 if passed > 0 else 0
            return VerificationSignal(
                is_verification=True,
                passed_count=passed,
                failed_count=failed,
                clean_pass=False,
                exit_code=exit_code,
                tier=tier,
                ambiguous=False,
                summary=f"Ran {ran_total}: {passed} passed, {failed} failed/errors (rc={exit_code})",
            )
        if m_ok and exit_code == 0 and ran_total > 0:
            return VerificationSignal(
                is_verification=True,
                passed_count=ran_total,
                failed_count=0,
                clean_pass=True,
                exit_code=exit_code,
                tier=3,
                ambiguous=False,
                summary=f"Ran {ran_total}: OK (rc=0)",
            )
        # Ran 0 tests or crashed mid-run
        failed = 0 if (exit_code == 0 and m_ok) else max(1, ran_total)
        return VerificationSignal(
            is_verification=True,
            passed_count=0,
            failed_count=failed,
            clean_pass=False,
            exit_code=exit_code,
            tier=0,
            ambiguous=(ran_total == 0),
            summary=f"Ran {ran_total} tests (rc={exit_code})",
        )

    # 3. Summary lines containing `N passed` / `M failed` / `K errors`
    summary_line = ""
    for ln in reversed(tail_lines):
        stripped = ln.strip()
        if not stripped:
            continue
        if (
            _RE_COUNT_PASSED.search(stripped)
            or _RE_COUNT_FAILED.search(stripped)
            or (_RE_COUNT_ERR_WORDS.search(stripped) and ("in " in stripped or "==" in stripped or "test" in stripped.lower()))
        ):
            summary_line = stripped
            break
    if summary_line:
        m_p = _RE_COUNT_PASSED.search(summary_line)
        m_f = _RE_COUNT_FAILED.search(summary_line)
        m_e = _RE_COUNT_ERR_WORDS.search(summary_line)
        passed = int(m_p.group(1)) if m_p else 0
        failed = (int(m_f.group(1)) if m_f else 0) + (int(m_e.group(1)) if m_e else 0)
        if passed > 0 or failed > 0:
            clean = exit_code == 0 and failed == 0 and passed > 0
            tier = 3 if clean else (2 if passed > 0 else 0)
            return VerificationSignal(
                is_verification=True,
                passed_count=passed,
                failed_count=failed,
                clean_pass=clean,
                exit_code=exit_code,
                tier=tier,
                ambiguous=False,
                summary=f"{passed} passed, {failed} failed (rc={exit_code})",
            )

    # 4. General verification/test/check command without structured numeric counts
    is_verify_cmd = _command_has_verifier(cmd_clean)
    if is_verify_cmd:
        has_err = bool(_RE_ERROR_MARKERS.search(tail_text))
        if exit_code == 0 and not has_err:
            return VerificationSignal(
                is_verification=True,
                passed_count=0,
                failed_count=0,
                clean_pass=True,
                exit_code=0,
                tier=1,
                ambiguous=True,
                summary="Verification command exited 0 cleanly",
            )
        return VerificationSignal(
            is_verification=True,
            passed_count=0,
            failed_count=1,
            clean_pass=False,
            exit_code=exit_code,
            tier=0,
            ambiguous=False,
            summary=f"Verification command failed (rc={exit_code})",
        )

    # 5. Any non-trivial command that fails with an explicit runtime/syntax/assertion error
    if exit_code != 0 and not _command_is_all_non_verify(cmd_clean) and _RE_ERROR_MARKERS.search(tail_text):
        return VerificationSignal(
            is_verification=True,
            passed_count=0,
            failed_count=1,
            clean_pass=False,
            exit_code=exit_code,
            tier=0,
            ambiguous=False,
            summary=f"Command failed with error (rc={exit_code})",
        )

    return None


def score_verification_with_s1(
    system1: "System1Client | None",
    command: str,
    output_text: str,
    signal: VerificationSignal,
) -> VerificationSignal:
    """Optionally score an ambiguous or tied verification signal with System 1."""
    if system1 is None:
        return signal
    snippet = (output_text or "")[-1800:]
    state = (
        f"Command: {command[:300]}\n"
        f"Exit code: {signal.exit_code}\n"
        f"Parsed summary: {signal.summary}\n"
        f"Output tail:\n{snippet}"
    )
    statement = (
        "This verification output indicates strong, clean progress toward passing all checks "
        "with minimal or zero remaining errors."
    )
    try:
        res = system1.noul_batch([state], statement=statement, batch_size=1)[0]
        return signal.with_s1_score(res.probability)
    except Exception:
        return signal


# ---------------------------------------------------------------------------
# Workspace Checkpoint Manager
# ---------------------------------------------------------------------------


@dataclass
class CheckpointRecord:
    checkpoint_id: str
    turn: int
    dir_path: Path
    manifest: dict[str, str]
    signal: VerificationSignal | None = None
    # Workspace files present at capture time but NOT snapshotted (e.g. total-bytes cap exceeded).
    # Restores never delete these, since their content was never preserved.
    skipped: frozenset[str] = field(default_factory=frozenset)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "turn": self.turn,
            "file_count": len(self.manifest),
            "signal": self.signal.to_dict() if self.signal else None,
        }


class WorkspaceCheckpointManager:
    """Tracks lightweight per-edit workspace checkpoints and best verified state."""

    def __init__(
        self,
        workspace_dir: str | Path,
        state_dir: str | Path,
        max_file_bytes: int = _DEFAULT_MAX_CHECKPOINT_FILE_BYTES,
        max_total_snapshot_bytes: int = _DEFAULT_MAX_TOTAL_SNAPSHOT_BYTES,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        resolved_state = Path(state_dir).resolve()
        if resolved_state.is_relative_to(self.workspace_dir):
            raise ValueError(
                f"Checkpoint state_dir {resolved_state} must be outside workspace_dir {self.workspace_dir}"
            )
        self.checkpoints_root = resolved_state / "checkpoints"
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)
        self.max_file_bytes = max_file_bytes
        self.max_total_snapshot_bytes = max(0, int(max_total_snapshot_bytes))

        self.checkpoints: dict[str, CheckpointRecord] = {}
        self.checkpoint_order: list[str] = []
        self.current_checkpoint_id: str | None = None
        self.best_checkpoint_id: str | None = None
        self._last_manifest: dict[str, str] = {}
        self._cp_counter = 0

        # Capture Turn-0 baseline manifest & snapshot so first edit is detected cleanly
        self.capture_initial()

    def _copy_manifest_to(
        self, manifest: dict[str, str], dest_dir: Path
    ) -> tuple[dict[str, str], frozenset[str]]:
        """Snapshot workspace files into `dest_dir` symlink-safely.

        Returns `(copied_manifest, skipped)` where `copied_manifest` maps each snapshotted path to the
        SHA-256 of the bytes ACTUALLY copied (never trusting a racing workspace), and `skipped` lists
        paths that were not preserved (symlinked, vanished, oversize, or over the total-bytes cap).
        """
        if dest_dir.is_symlink():
            dest_dir.unlink()
        elif dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied: dict[str, str] = {}
        skipped: set[str] = set()
        total = 0
        for rel in sorted(manifest):
            try:
                sfd, sst = _open_regular_file_nofollow(self.workspace_dir, rel)
            except (OSError, CheckpointIntegrityError):
                skipped.add(rel)
                continue
            try:
                size = int(sst.st_size)
                if size > self.max_file_bytes or total + size > self.max_total_snapshot_bytes:
                    skipped.add(rel)
                    continue
                digest = _write_file_atomic_nofollow(dest_dir, rel, sfd, sst.st_mode)
                copied[rel] = digest
                total += size
            except (OSError, CheckpointIntegrityError):
                skipped.add(rel)
            finally:
                os.close(sfd)
        return copied, frozenset(skipped)

    def _make_cp_id(self, turn: int) -> str:
        base = f"cp_turn_{turn}"
        if base not in self.checkpoints:
            return base
        self._cp_counter += 1
        return f"{base}_{self._cp_counter}"

    def capture_initial(self) -> CheckpointRecord:
        manifest = compute_workspace_manifest(self.workspace_dir, self.max_file_bytes)
        cp_id = "cp_turn_0"
        cp_dir = self.checkpoints_root / cp_id
        copied, skipped = self._copy_manifest_to(manifest, cp_dir)
        rec = CheckpointRecord(
            checkpoint_id=cp_id,
            turn=0,
            dir_path=cp_dir,
            manifest=copied,
            signal=None,
            skipped=skipped,
        )
        self.checkpoints[cp_id] = rec
        self.checkpoint_order.append(cp_id)
        self.current_checkpoint_id = cp_id
        self._last_manifest = dict(manifest)
        return rec

    def capture_if_modified(self, turn: int) -> CheckpointRecord | None:
        """Capture a new checkpoint if tracked workspace files changed since last snapshot."""
        cur_manifest = compute_workspace_manifest(self.workspace_dir, self.max_file_bytes)
        if cur_manifest == self._last_manifest:
            return None
        cp_id = self._make_cp_id(turn)
        cp_dir = self.checkpoints_root / cp_id
        copied, skipped = self._copy_manifest_to(cur_manifest, cp_dir)
        rec = CheckpointRecord(
            checkpoint_id=cp_id,
            turn=turn,
            dir_path=cp_dir,
            manifest=copied,
            signal=None,
            skipped=skipped,
        )
        self.checkpoints[cp_id] = rec
        self.checkpoint_order.append(cp_id)
        self.current_checkpoint_id = cp_id
        self._last_manifest = dict(cur_manifest)
        return rec

    def record_verification(
        self,
        signal: VerificationSignal,
        command: str = "",
        output_text: str = "",
        system1: "System1Client | None" = None,
    ) -> tuple[bool, VerificationSignal]:
        """Attach a verification signal to the current checkpoint and update `best_checkpoint_id`.

        Returns `(improved_best, final_signal)`.
        """
        cur_id = self.current_checkpoint_id
        if cur_id is None or cur_id not in self.checkpoints:
            return False, signal
        cur_rec = self.checkpoints[cur_id]

        # Score with System 1 only when signal is ambiguous or ties best checkpoint's core rank
        best_rec = self.checkpoints.get(self.best_checkpoint_id) if self.best_checkpoint_id else None
        needs_s1 = signal.ambiguous
        if (
            not needs_s1
            and best_rec is not None
            and best_rec.signal is not None
            and best_rec.checkpoint_id != cur_id
            and signal.rank_tuple[:3] == best_rec.signal.rank_tuple[:3]
            and signal.tier >= 1
        ):
            needs_s1 = True
        if needs_s1 and system1 is not None:
            signal = score_verification_with_s1(system1, command, output_text, signal)

        # Keep the highest-tier verification observed on this exact unchanged workspace state.
        # An uncounted Tier-1 signal (e.g. a linter or ad-hoc check exiting 0) must NEVER overwrite
        # an explicit counted failure observed on the same unmodified manifest: the test suite
        # already told us this exact state is failing.
        prev = cur_rec.signal
        uncounted = signal.passed_count == 0 and signal.failed_count == 0
        if prev is not None and prev.failed_count > 0 and uncounted:
            return False, prev
        if prev is None or signal.rank_tuple >= prev.rank_tuple:
            cur_rec.signal = signal

        # Only consider non-Turn-0 checkpoints (or any checkpoint with verified passes) as best
        improved = False
        if cur_rec.turn > 0 and (signal.tier >= 1 or signal.passed_count > 0):
            if best_rec is None or best_rec.signal is None:
                self.best_checkpoint_id = cur_id
                improved = True
            elif cur_rec.signal.rank_tuple > best_rec.signal.rank_tuple:
                self.best_checkpoint_id = cur_id
                improved = True

        return improved, cur_rec.signal

    @property
    def current_record(self) -> CheckpointRecord | None:
        if self.current_checkpoint_id:
            return self.checkpoints.get(self.current_checkpoint_id)
        return None

    @property
    def best_record(self) -> CheckpointRecord | None:
        if self.best_checkpoint_id:
            return self.checkpoints.get(self.best_checkpoint_id)
        return None

    def has_clean_pass(self) -> bool:
        best = self.best_record
        if best and best.signal and best.signal.clean_pass:
            return True
        cur = self.current_record
        if cur and cur.signal and cur.signal.clean_pass:
            return True
        return False

    def current_is_clean_pass(self) -> bool:
        cur = self.current_record
        return bool(cur and cur.signal and cur.signal.clean_pass)

    def should_restore_best(self) -> tuple[bool, str]:
        """Return `(should_restore, reason)` for the end-of-run anti-regression guard."""
        best = self.best_record
        cur = self.current_record
        if best is None or best.signal is None or cur is None:
            return False, "no_best_checkpoint"
        if best.checkpoint_id == cur.checkpoint_id:
            return False, "already_at_best"
        if best.manifest == cur.manifest:
            return False, "identical_manifest"

        # Case 1: Current state was verified and scored strictly worse than best
        if cur.signal is not None:
            if cur.signal.rank_tuple < best.signal.rank_tuple:
                return (
                    True,
                    f"final_state_regressed ({cur.signal.summary} < best {best.checkpoint_id}: {best.signal.summary})",
                )
            return False, "current_not_worse"

        # Case 2: Current state has unverified edits after a previously verified clean pass (Tier 3)
        if best.signal.clean_pass and best.signal.tier >= 3:
            return (
                True,
                f"unverified_edits_after_clean_pass (best {best.checkpoint_id}: {best.signal.summary})",
            )

        return False, "unverified_after_partial"

    def restore_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        """Restore `checkpoint_id` cleanly back into `workspace_dir` (symlink-safe, SHA-256 verified).

        Phase 1 verifies EVERY snapshot file that will be written (regular file, no symlinks,
        SHA-256 equals `rec.manifest[rel]`) before touching the workspace, so a tampered snapshot
        raises `CheckpointIntegrityError` with the workspace unmodified. Phase 2 removes added files
        and writes each file through an `O_NOFOLLOW` dir-fd walk + same-dir temp + `os.replace()`,
        so a symlink planted in the workspace (file or directory component) can never redirect a
        write outside `workspace_dir`.
        """
        rec = self.checkpoints.get(checkpoint_id)
        if rec is None:
            raise KeyError(f"Unknown checkpoint_id: {checkpoint_id}")

        cur_manifest = compute_workspace_manifest(self.workspace_dir, self.max_file_bytes)
        removed: list[str] = []
        restored: list[str] = []
        skipped: list[str] = []

        def _dst_is_clean_regular(rel: str) -> bool:
            try:
                fd, _st = _open_regular_file_nofollow(self.workspace_dir, rel)
            except (OSError, CheckpointIntegrityError):
                return False
            os.close(fd)
            return True

        to_write = [
            rel
            for rel in sorted(rec.manifest.keys())
            if cur_manifest.get(rel) != rec.manifest.get(rel) or not _dst_is_clean_regular(rel)
        ]

        # Phase 1: verify snapshot integrity before modifying anything
        for rel in to_write:
            try:
                sfd, _sst = _open_regular_file_nofollow(rec.dir_path, rel)
            except (OSError, CheckpointIntegrityError) as exc:
                raise CheckpointIntegrityError(
                    f"Checkpoint {checkpoint_id} snapshot file {rel!r} is missing or unsafe: {exc}"
                ) from exc
            try:
                digest = _sha256_fd(sfd)
            finally:
                os.close(sfd)
            if digest != rec.manifest[rel]:
                raise CheckpointIntegrityError(
                    f"Checkpoint {checkpoint_id} snapshot file {rel!r} failed SHA-256 verification"
                )

        # Phase 2a: remove newly added tracked files that were not in the target checkpoint
        for rel in sorted(cur_manifest.keys()):
            if rel in rec.manifest or rel in rec.skipped:
                continue
            if _unlink_nofollow(self.workspace_dir, rel):
                removed.append(rel)

        # Phase 2b: write verified snapshot files back into workspace_dir
        for rel in to_write:
            sfd, sst = _open_regular_file_nofollow(rec.dir_path, rel)
            try:
                _write_file_atomic_nofollow(
                    self.workspace_dir,
                    rel,
                    sfd,
                    sst.st_mode,
                    expected_sha256=rec.manifest[rel],
                )
                restored.append(rel)
            except CheckpointIntegrityError:
                skipped.append(rel)
            finally:
                os.close(sfd)

        self.current_checkpoint_id = checkpoint_id
        self._last_manifest = compute_workspace_manifest(self.workspace_dir, self.max_file_bytes)
        return {
            "restored_checkpoint_id": checkpoint_id,
            "files_restored": restored,
            "files_removed": removed,
            "files_skipped_unsafe": skipped,
            "signal": rec.signal.to_dict() if rec.signal else None,
        }

    def stats(self) -> dict[str, Any]:
        best = self.best_record
        cur = self.current_record
        return {
            "total_checkpoints": len(self.checkpoints),
            "current_checkpoint_id": self.current_checkpoint_id,
            "best_checkpoint_id": self.best_checkpoint_id,
            "best_signal": best.signal.to_dict() if (best and best.signal) else None,
            "current_signal": cur.signal.to_dict() if (cur and cur.signal) else None,
        }
