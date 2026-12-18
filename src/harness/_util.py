"""Shared hardened stdlib utilities for DidItHappen / Local System-1 Harness.

Zero third-party dependencies. Consolidates:
- Environment file parsing (single consistent implementation)
- Scheme/host-validated HTTP JSON client with bounded reads and transient retry/backoff
- Hardened read-only SQLite connections (`as_uri`, `PRAGMA query_only`, authorizer, progress deadline, limits)
- Safe FTS5 query sanitization
- Atomic symlink-safe file writes and CSV formula neutralization
- External XDG state directory resolution
"""

from __future__ import annotations

import http.client
import json
import os
import random
import re
import socket
import sqlite3
import ssl
import tempfile
import time
import urllib.parse
from datetime import date, datetime
from pathlib import Path
from typing import Any

# Loopback hostnames permitted over plain HTTP for local inference services (e.g. Laya/Ollama)
LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_MAX_HTTP_BYTES: int = 16 * 1024 * 1024  # 16 MiB
DEFAULT_SQLITE_LIMIT_LENGTH: int = 10_000_000  # 10 MB max blob/string
DEFAULT_SQLITE_QUERY_TIMEOUT_S: float = 15.0

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CSV_DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\uff1d", "\uff0b", "\uff0d", "\uff20")

_SAFE_READONLY_PRAGMAS = frozenset({
    "query_only",
    "table_info",
    "table_xinfo",
    "table_list",
    "index_list",
    "index_info",
    "foreign_key_list",
})


# ---------------------------------------------------------------------------
# Environment File Parsing
# ---------------------------------------------------------------------------


def parse_env_file(env_file: str | Path | None, *, max_bytes: int = 256 * 1024) -> dict[str, str]:
    """Parse a dotenv-style KEY=VALUE file safely without executing shell syntax."""
    if not env_file:
        return {}
    p = Path(env_file).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Environment file not found: {p}")
    st = os.lstat(p)
    if st.st_size > max_bytes:
        raise ValueError(f"Environment file too large ({st.st_size} bytes > {max_bytes}): {p}")
    env_vals: dict[str, str] = {}
    for raw_line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        if k:
            env_vals[k] = v
    return env_vals


def load_env_file_if_unset(env_file: str | Path | None) -> dict[str, str]:
    """Load unset environment variables from env_file into os.environ."""
    if not env_file:
        return {}
    p = Path(env_file).expanduser()
    if not p.is_file():
        return {}
    loaded: dict[str, str] = {}
    for k, v in parse_env_file(p).items():
        if k and v and not os.environ.get(k):
            os.environ[k] = v
            loaded[k] = v
    return loaded


# ---------------------------------------------------------------------------
# Scheme/Host-Validated HTTP JSON Client (with Retry & Bounded Reads)
# ---------------------------------------------------------------------------


def validate_url(
    url: str,
    *,
    allow_loopback_http: bool = True,
    allowed_hosts: set[str] | frozenset[str] | None = None,
) -> urllib.parse.SplitResult:
    """Validate URL scheme and optional host allowlist to prevent SSRF / cleartext secret leaks."""
    parsed = urllib.parse.urlsplit(str(url or "").strip())
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"URL missing hostname: {url!r}")
    if scheme == "https":
        pass
    elif scheme == "http":
        if not (allow_loopback_http and host in LOOPBACK_HOSTS):
            raise ValueError(
                f"Cleartext HTTP is only permitted for loopback hosts ({sorted(LOOPBACK_HOSTS)}), got: {url!r}"
            )
    else:
        raise ValueError(f"Unsupported URL scheme {scheme!r} in {url!r}; only https (or loopback http) allowed.")
    if allowed_hosts is not None:
        normalized_allowed = {h.lower() for h in allowed_hosts}
        if host not in normalized_allowed:
            raise ValueError(f"Host {host!r} is not in allowed hosts {sorted(normalized_allowed)}")
    return parsed


def _is_retryable_exc(exc: Exception) -> bool:
    return isinstance(
        exc,
        (
            TimeoutError,
            socket.timeout,
            ssl.SSLError,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            http.client.RemoteDisconnected,
            http.client.IncompleteRead,
            OSError,
        ),
    )


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    method: str = "POST",
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
    max_retries: int = 2,
    backoff_s: float = 0.4,
    max_response_bytes: int = DEFAULT_MAX_HTTP_BYTES,
    allow_loopback_http: bool = True,
    allowed_hosts: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Perform a bounded JSON HTTP request with transient retry/backoff and scheme validation."""
    parsed = validate_url(
        url,
        allow_loopback_http=allow_loopback_http,
        allowed_hosts=allowed_hosts,
    )
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    req_headers = {"Accept": "application/json"}
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )

    last_err: Exception | None = None
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        conn = conn_cls(host, port, timeout=timeout_s)
        try:
            conn.request(method, path, body=body_bytes, headers=req_headers)
            resp = conn.getresponse()
            raw_bytes = resp.read(max_response_bytes + 1)
            if len(raw_bytes) > max_response_bytes:
                raise RuntimeError(
                    f"HTTP response from {host} exceeded {max_response_bytes} byte limit"
                )
            text = raw_bytes.decode("utf-8", errors="replace")
            if resp.status in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                last_err = RuntimeError(f"HTTP {resp.status} from {url}: {text[:500]}")
                sleep_s = backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(sleep_s)
                continue
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status} from {url}: {text[:500]}")
            return json.loads(text) if text else {}
        except Exception as exc:
            last_err = exc
            if attempt + 1 < attempts and _is_retryable_exc(exc):
                sleep_s = backoff_s * (2**attempt) + random.uniform(0.0, 0.25)
                time.sleep(sleep_s)
                continue
            raise
        finally:
            conn.close()
    assert last_err is not None
    raise last_err


# ---------------------------------------------------------------------------
# Hardened Read-Only SQLite Connections
# ---------------------------------------------------------------------------


def sqlite_readonly_uri(db_path: str | Path) -> str:
    """Build a properly URI-encoded read-only SQLite file URI (`as_uri()` escapes `?`, `#`, `%`)."""
    p = Path(db_path).expanduser().resolve()
    return p.as_uri() + "?mode=ro"


def set_readonly_authorizer(
    conn: sqlite3.Connection,
    *,
    allowed_tables: set[str] | frozenset[str] | None = None,
) -> None:
    """Install a strict read-only SQLite authorizer blocking writes, ATTACH, and unsafe PRAGMAs."""
    allowed_norm = {t.lower() for t in allowed_tables} if allowed_tables is not None else None

    def _authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        source: str | None,
    ) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
            return sqlite3.SQLITE_OK
        if hasattr(sqlite3, "SQLITE_RECURSIVE") and action == sqlite3.SQLITE_RECURSIVE:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            if allowed_norm is not None and arg1:
                tbl = arg1.lower()
                if tbl != "sqlite_master" and tbl not in allowed_norm:
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            pname = (arg1 or "").lower()
            if pname in _SAFE_READONLY_PRAGMAS:
                if pname == "query_only" and arg2 is not None:
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(_authorizer)


def set_query_deadline(conn: sqlite3.Connection, timeout_s: float | None = DEFAULT_SQLITE_QUERY_TIMEOUT_S) -> None:
    """Attach (or clear when timeout_s is None) a SQLite progress handler deadline to stop runaway queries."""
    if timeout_s is None or timeout_s <= 0:
        conn.set_progress_handler(None, 0)
        return
    deadline = time.monotonic() + float(timeout_s)
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)


def open_readonly_sqlite(
    db_path: str | Path,
    *,
    install_authorizer: bool = True,
    allowed_tables: set[str] | frozenset[str] | None = None,
    timeout_s: float | None = DEFAULT_SQLITE_QUERY_TIMEOUT_S,
    max_length_bytes: int = DEFAULT_SQLITE_LIMIT_LENGTH,
) -> sqlite3.Connection:
    """Open a SQLite DB strictly read-only with URI encoding, query_only, limits, deadline, and authorizer."""
    uri = sqlite_readonly_uri(db_path)
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
        if hasattr(conn, "setlimit") and hasattr(sqlite3, "SQLITE_LIMIT_LENGTH"):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, int(max_length_bytes))
        if timeout_s is not None:
            set_query_deadline(conn, timeout_s)
        if install_authorizer:
            set_readonly_authorizer(conn, allowed_tables=allowed_tables)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
    except Exception:
        conn.close()
        raise
    return conn


# ---------------------------------------------------------------------------
# FTS5 Query Sanitization & Date Parsing
# ---------------------------------------------------------------------------


def sanitize_fts_query(query: str, *, max_tokens: int = 12, exact_phrase: bool = False) -> str:
    """Sanitize arbitrary user/LLM text into a guaranteed-valid FTS5 MATCH expression."""
    raw = str(query or "").strip()
    if not raw:
        return ""
    if exact_phrase:
        escaped = raw.replace('"', '""')
        return f'"{escaped}"'
    tokens = _FTS_TOKEN_RE.findall(raw)[: max(1, int(max_tokens))]
    if not tokens:
        return ""
    return " ".join(f'"{t}"' for t in tokens)


def parse_common_date(val: Any) -> date | None:
    """Parse ISO or common US/text date formats into a datetime.date (or None)."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s:
        return None
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    for fmt in ("%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y", "%d-%b-%Y", "%b %d, %Y"):
        try:
            return datetime.strptime(s[:20], fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# Atomic Symlink-Safe Writes, CSV Formula Neutralization & External State Dir
# ---------------------------------------------------------------------------


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
    refuse_symlink: bool = True,
) -> Path:
    """Write text atomically to path using a same-directory temp file + os.replace()."""
    target = Path(path)
    if refuse_symlink:
        if target.is_symlink():
            raise ValueError(f"Refusing to write to symlink target: {target}")
        if target.parent.is_symlink():
            raise ValueError(f"Refusing to write into symlink directory: {target.parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as fh:
            fh.write(content)
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def escape_csv_formula(val: Any) -> str:
    """Neutralize spreadsheet formula injection (CWE-1236) on untrusted text cells."""
    if val is None:
        return ""
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val)
    if not s:
        return ""
    stripped = s.lstrip(" ")
    if s[0] in _CSV_DANGEROUS_PREFIXES or (stripped and stripped[0] in _CSV_DANGEROUS_PREFIXES):
        return "'" + s
    return s


def default_external_state_dir(run_id: str | None = None) -> Path:
    """Return a default state directory strictly OUTSIDE any agent workspace."""
    xdg = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "state")
    root = base / "didithappen"
    if run_id:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id)).strip("._") or "run"
        return root / safe_id
    return root


def validate_allowed_root(path: str | Path, allowed_roots: list[Path] | None) -> Path:
    """Resolve path and verify it falls within one of allowed_roots (when configured)."""
    resolved = Path(path).expanduser().resolve()
    if allowed_roots:
        for root in allowed_roots:
            try:
                if resolved.is_relative_to(root.resolve()):
                    return resolved
            except ValueError:
                continue
        raise PermissionError(
            f"Path {resolved} is outside allowed roots: {[str(r) for r in allowed_roots]}"
        )
    return resolved


def parse_allowed_roots_env(env_var: str = "HARNESS_MCP_ROOTS") -> list[Path] | None:
    """Parse colon-separated allowed root paths from env var (None if unset)."""
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return None
    roots = [Path(p.strip()).expanduser().resolve() for p in raw.split(":") if p.strip()]
    return roots or None
