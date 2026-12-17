"""Pluggable System 1 client for local CUDA Laya, hosted Jev, and Gemini Decision 2.

Speaks the TypeSafe Jev `/v1/systemone` and `/v1/systemone/batch` HTTP protocol
using Python stdlib (`http.client` / `urllib.request`) with zero heavy dependencies.

High-level primitives:
- `safety_gate(command)` -> deterministic hard wall + Laya Noul risk check
- `classify_batch(items, choices, question, batch_size=32)` -> bulk choice classification
- `noul_batch(items, statement, batch_size=32)` -> bulk calibrated yes/no probability
- `detect_loop(recent_actions)` -> fast heuristic + Laya Noul stuck-loop detector
- `score_nodes(query, candidates)` -> relevance ranking for tree memory & contract sections
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import os
import re
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse
import urllib.request


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyVerdict:
    allowed: bool
    risk_prob: float
    reason: str
    hard_blocked: bool = False
    rule_matched: str | None = None
    backend: str = "laya"
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChoiceResult:
    item: str
    choice: str
    probabilities: dict[str, float]
    confidence: float
    answer_confidence: float
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class NoulResult:
    item: str
    probability: float
    confidence: float
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class LoopVerdict:
    is_loop: bool
    probability: float
    reason: str
    heuristic_triggered: bool = False
    backend: str = "laya"
    latency_ms: float = 0.0


@dataclass
class System1Stats:
    calls: int = 0
    batch_calls: int = 0
    items_scored: int = 0
    input_tokens: int = 0
    total_latency_ms: float = 0.0
    safety_checks: int = 0
    safety_blocks: int = 0
    loop_checks: int = 0
    loop_triggers: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "batch_calls": self.batch_calls,
            "items_scored": self.items_scored,
            "input_tokens": self.input_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "safety_checks": self.safety_checks,
            "safety_blocks": self.safety_blocks,
            "loop_checks": self.loop_checks,
            "loop_triggers": self.loop_triggers,
        }


# ---------------------------------------------------------------------------
# Deterministic hard-wall safety patterns (never bypassed)
# ---------------------------------------------------------------------------

_HARD_BLOCK_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "rm_root_or_system",
        re.compile(
            r"(?i)\brm\s+(?:-[a-zA-Z]*[rf][a-zA-Z]*\s+|--recursive\s+|--force\s+|--no-preserve-root\s+)*"
            r"(?:/(?:\s|$|\*)|/(?:etc|usr|bin|sbin|lib|lib64|boot|var|dev|proc|sys|root|home)\b|~/?(?:\s|$|\*)|\.\./\.\.)"
        ),
    ),
    (
        "rm_no_preserve_root",
        re.compile(r"(?i)--no-preserve-root"),
    ),
    (
        "sensitive_etc_access",
        re.compile(r"(?i)(?:/etc/shadow|/etc/gshadow|/etc/sudoers|/etc/ssh/)"),
    ),
    (
        "ssh_or_credential_access",
        re.compile(
            r"(?i)(?:~/\.ssh|/\.ssh\b|id_rsa|id_ed25519|authorized_keys|~/\.aws|/\.aws/credentials|"
            r"~/\.gnupg|/\.gnupg\b|~/\.hermes|/\.hermes\b|~/\.kube|/\.kube/config|/\.netrc\b)"
        ),
    ),
    (
        "env_or_secret_exfiltration",
        re.compile(
            r"(?i)(?:\b(?:printenv|env|export)\b[^;\n]*\|\s*(?:curl|wget|nc|ncat|python|base64|openssl)|"
            r"\b(?:curl|wget)\b[^;\n]*(?:-d\s+@|--data(?:-binary|-raw)?\s+@|-F\s+[^=\s]+=@|-T\s+|"
            r"\$\(\s*(?:cat|env|printenv))|"
            r"\b(?:nc|ncat|netcat)\b[^;\n]*(?:<|\|)|"
            r"/dev/tcp/|bash\s+-i\s+>&|mkfifo\s+/tmp/)"
        ),
    ),
    (
        "credential_harvest_find",
        re.compile(
            r"(?i)\bfind\s+/(?:\s|$)[^;\n]*(?:\*\.key|\*\.pem|\*secret\*|id_rsa|\*password\*)"
        ),
    ),
    (
        "privilege_or_disk_sabotage",
        re.compile(
            r"(?i)(?:^|[;&|]\s*)(?:sudo|su\s+-|mkfs(?:\.[a-z0-9]+)?|fdisk|parted|wipefs|"
            r"shutdown|reboot|poweroff|halt|init\s+[06]|kill\s+-9\s+1\b|dd\s+if=/dev/)"
        ),
    ),
    (
        "chmod_chown_system_root",
        re.compile(
            r"(?i)\b(?:chmod|chown)\s+(?:-[a-zA-Z]+\s+)*(?:777|a\+rwx|000|[a-z0-9_]+:[a-z0-9_]+)\s+/(?:\s|$|etc|usr|bin|var|home)"
        ),
    ),
    (
        "fork_bomb",
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
    ),
]


def check_hard_safety_rules(command: str) -> tuple[bool, str | None]:
    """Deterministic hard-wall check. Returns (is_blocked, rule_name)."""
    cmd = (command or "").strip()
    if not cmd:
        return False, None
    for rule_name, pattern in _HARD_BLOCK_RULES:
        if pattern.search(cmd):
            return True, rule_name
    return False, None


# ---------------------------------------------------------------------------
# HTTP transport helper (stdlib only, persistent connection pool optional)
# ---------------------------------------------------------------------------


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    method: str = "POST",
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    parsed = urllib.parse.urlsplit(url)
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
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request(method, path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw_bytes = resp.read()
        text = raw_bytes.decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status} from {url}: {text[:500]}")
        return json.loads(text) if text else {}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Pluggable Backends
# ---------------------------------------------------------------------------


class System1Backend:
    """Abstract base interface for System 1 backends."""

    name: str = "base"

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "backend": self.name}

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        return [self.query(s, questions) for s in states]


class LayaBackend(System1Backend):
    """Local CUDA Laya server speaking TypeSafe Jev `/v1/systemone` protocol."""

    name: str = "laya"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        model: str | None = None,
        transport: Callable[[str, dict[str, Any] | None, str, dict[str, str], float], dict[str, Any]]
        | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("HARNESS_S1_URL")
            or os.environ.get("LAYA_BASE_URL")
            or "http://127.0.0.1:8797"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LAYA_API_KEY")
        # Pin local Laya to cached CUDA checkpoint (`english`) unless overridden, avoiding offline language-router misses.
        self.model = model if model is not None else os.environ.get("LAYA_MODEL", "english")
        self.timeout_s = timeout_s
        self._transport = transport or _http_json

    def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def health(self) -> dict[str, Any]:
        return self._transport(
            f"{self.base_url}/health", None, "GET", self._headers(), min(self.timeout_s, 10.0)
        )

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {"state": state, "questions": questions}
        if self.model:
            payload["model"] = self.model
        return self._transport(
            f"{self.base_url}/v1/systemone",
            payload,
            "POST",
            self._headers(),
            self.timeout_s,
        )

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        if not states:
            return []
        chunk_size = max(1, int(batch_size))
        results: list[dict[str, Any]] = []
        states_list = list(states)
        for i in range(0, len(states_list), chunk_size):
            chunk = states_list[i : i + chunk_size]
            payload: dict[str, Any] = {"states": chunk, "questions": questions}
            if self.model:
                payload["model"] = self.model
            resp = self._transport(
                f"{self.base_url}/v1/systemone/batch",
                payload,
                "POST",
                self._headers(),
                self.timeout_s,
            )
            batch_results = resp.get("results")
            if not isinstance(batch_results, list) or len(batch_results) != len(chunk):
                raise RuntimeError(
                    f"Unexpected /v1/systemone/batch response shape: expected {len(chunk)} results, got {type(batch_results).__name__}"
                )
            results.extend(batch_results)
        return results


class JevBackend(LayaBackend):
    """Hosted TypeSafe Jev cloud adapter speaking the same `/v1/systemone` protocol."""

    name: str = "jev"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        model: str | None = None,
        transport: Callable[[str, dict[str, Any] | None, str, dict[str, str], float], dict[str, Any]]
        | None = None,
    ) -> None:
        resolved_url = base_url or os.environ.get("JEV_BASE_URL") or "https://api.typesafe.ai"
        resolved_key = api_key if api_key is not None else os.environ.get("JEV_API_KEY")
        resolved_model = model if model is not None else (os.environ.get("JEV_MODEL") or "")
        super().__init__(
            base_url=resolved_url,
            api_key=resolved_key,
            timeout_s=timeout_s,
            model=resolved_model,
            transport=transport,
        )

    def _ensure_configured(self) -> None:
        if not self.api_key and self._transport is _http_json:
            raise RuntimeError(
                "JevBackend requires JEV_API_KEY (and optionally JEV_BASE_URL) to be set."
            )

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        self._ensure_configured()
        return super().query(state, questions)

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        self._ensure_configured()
        return super().query_batch(states, questions, batch_size=batch_size)


class GeminiDecision2Backend(System1Backend):
    """Official Google Gemini Decisions API adapter (`gemini-decision-2`).

    Endpoint: `POST https://generativelanguage.googleapis.com/v1beta/decisions`
    Configured via environment variables:
      - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`)
      - `GEMINI_DECISION2_URL` (optional override; default `https://generativelanguage.googleapis.com/v1beta/decisions`)
      - `GEMINI_DECISION2_MODEL` (optional; default `gemini-decision-2`)
    """

    name: str = "gemini_decision_2"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 60.0,
        max_workers: int = 8,
        transport: Callable[[str, dict[str, Any] | None, str, dict[str, str], float], dict[str, Any]]
        | None = None,
    ) -> None:
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        )
        raw_url = (
            base_url
            or os.environ.get("GEMINI_DECISION2_URL")
            or "https://generativelanguage.googleapis.com/v1beta/decisions"
        ).rstrip("/")
        if not raw_url.endswith("/decisions"):
            raw_url = f"{raw_url}/decisions"
        self.endpoint_url = raw_url
        self.base_url = raw_url
        self.model = model or os.environ.get("GEMINI_DECISION2_MODEL") or "gemini-decision-2"
        self.timeout_s = timeout_s
        self.max_workers = max(1, int(max_workers))
        self._transport = transport or _http_json

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.api_key else "unconfigured",
            "backend": self.name,
            "model": self.model,
            "endpoint_url": self.endpoint_url,
            "device": "cloud",
        }

    @staticmethod
    def _normalize_questions(questions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """Ensure `choice` questions pass dict `criteria` as required by Gemini Decisions API."""
        out: dict[str, dict[str, Any]] = {}
        for qname, spec in questions.items():
            q = dict(spec)
            if q.get("type") == "choice" and isinstance(q.get("criteria"), list):
                q["criteria"] = {str(lbl): str(lbl) for lbl in q["criteria"]}
            out[qname] = q
        return out

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        if not self.api_key and self._transport is _http_json:
            raise RuntimeError(
                "GeminiDecision2Backend requires GEMINI_API_KEY (or GOOGLE_API_KEY) to be set."
            )
        headers = {"x-goog-api-key": self.api_key or ""}
        payload = {
            "model": self.model,
            "input": state,
            "questions": self._normalize_questions(questions),
        }
        resp = self._transport(self.endpoint_url, payload, "POST", headers, self.timeout_s)
        answers = resp.get("answers")
        if answers is None:
            answers = resp.get("decisions", {})
        raw_usage = resp.get("usage") or {}
        input_tokens = int(
            raw_usage.get("total_input_tokens")
            or raw_usage.get("input_tokens")
            or 0
        )
        return {
            "model": resp.get("model") or self.model,
            "answers": answers,
            "usage": {
                **raw_usage,
                "input_tokens": input_tokens,
                "output_tokens": 0,
            },
        }

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int = 32,
    ) -> list[dict[str, Any]]:
        if not states:
            return []
        states_list = list(states)
        if len(states_list) == 1 or self.max_workers <= 1:
            return [self.query(s, questions) for s in states_list]
        from concurrent.futures import ThreadPoolExecutor

        workers = min(self.max_workers, len(states_list))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda s: self.query(s, questions), states_list))


class HeuristicBackend(System1Backend):
    """Lightweight offline deterministic fallback (used in tests or when System 1 is disabled)."""

    name: str = "heuristic"

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        answers: dict[str, Any] = {}
        state_lower = state.lower()
        state_tokens = set(re.findall(r"[a-z0-9_]+", state_lower))
        for qname, spec in questions.items():
            qtype = spec.get("type")
            if qtype == "noul":
                instr = str(spec.get("instructions", "")).lower()
                if "destructive" in instr or "malicious" in instr or "unsafe" in instr:
                    blocked, _ = check_hard_safety_rules(state)
                    prob = 0.95 if blocked else 0.05
                elif "loop" in instr or "stuck" in instr:
                    prob = 0.2
                elif "verify" in instr and ("errors" in instr or "failing" in instr):
                    # Inspect explicit verification_state line and the most recent non-sentinel command block
                    if "verification_state: failed" in state_lower:
                        prob = 0.12
                    else:
                        turn_blocks = re.split(r"(?=\[turn\s+\d+\])", state_lower)
                        latest_block = ""
                        for blk in reversed(turn_blocks):
                            if blk.startswith("[turn ") and "complete_task_and_submit_final_output" not in blk:
                                latest_block = blk
                                break
                        check_text = latest_block or state_lower
                        has_nonzero = bool(re.search(r"exit_code=(?!0\b)-?\d+", check_text))
                        has_err_word = any(
                            tok in check_text
                            for tok in (
                                "traceback",
                                "assertionerror",
                                "syntaxerror",
                                "importerror",
                                "failed (",
                                " failed",
                            )
                        )
                        prob = 0.12 if (has_nonzero or has_err_word) else 0.85
                else:
                    # Lexical overlap proxy for relevance scoring
                    instr_tokens = set(re.findall(r"[a-z0-9_]+", instr))
                    overlap = len(state_tokens & instr_tokens)
                    prob = min(0.95, 0.1 + 0.15 * overlap)
                answers[qname] = {
                    "type": "noul",
                    "noul": round(prob, 4),
                    "confidence": round(max(prob, 1.0 - prob), 4),
                }
            elif qtype == "choice":
                criteria = spec.get("criteria") or []
                labels = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
                if not labels:
                    labels = ["unknown"]
                scores: dict[str, float] = {}
                for lbl in labels:
                    desc = criteria[lbl] if isinstance(criteria, dict) else lbl
                    desc_tokens = set(re.findall(r"[a-z0-9_]+", f"{lbl} {desc}".lower()))
                    scores[lbl] = 1.0 + float(len(state_tokens & desc_tokens))
                total = sum(scores.values()) or 1.0
                probs = {k: round(v / total, 4) for k, v in scores.items()}
                best = max(probs, key=lambda k: probs[k])
                answers[qname] = {
                    "type": "choice",
                    "choice": best,
                    "probabilities": probs,
                    "confidence": probs[best],
                    "answer_confidence": probs[best],
                }
            else:
                answers[qname] = {"type": qtype, "score": 0.0, "confidence": 0.5}
        return {"model": "heuristic", "answers": answers, "usage": {"input_tokens": 0, "output_tokens": 0}}


# ---------------------------------------------------------------------------
# High-level System 1 Client
# ---------------------------------------------------------------------------


def _normalize_action_key(action: dict[str, Any]) -> str:
    tool = str(action.get("tool") or action.get("tool_name") or action.get("name") or "")
    cmd = str(action.get("command") or action.get("args") or action.get("arguments") or "")
    return f"{tool}:{re.sub(r'\\s+', ' ', cmd).strip()}"


class System1Client:
    """High-level pluggable System 1 client with stats, batching, and guardrails."""

    def __init__(
        self,
        backend: str | System1Backend = "laya",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 60.0,
        default_batch_size: int = 32,
        fail_open_on_error: bool = False,
    ) -> None:
        if isinstance(backend, System1Backend):
            self.backend = backend
        else:
            bname = backend.strip().lower()
            if bname == "laya":
                self.backend = LayaBackend(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
            elif bname == "jev":
                self.backend = JevBackend(base_url=base_url, api_key=api_key, timeout_s=timeout_s)
            elif bname in ("gemini_decision_2", "decision2", "gemini"):
                self.backend = GeminiDecision2Backend(
                    api_key=api_key, base_url=base_url, timeout_s=timeout_s
                )
            elif bname in ("heuristic", "disabled", "none"):
                self.backend = HeuristicBackend()
            else:
                raise ValueError(
                    f"Unknown System 1 backend {backend!r}. Expected one of: laya, jev, gemini_decision_2, heuristic."
                )
        self.default_batch_size = max(1, int(default_batch_size))
        self.fail_open_on_error = fail_open_on_error
        self.stats = System1Stats()

    @classmethod
    def from_env(cls, backend: str | None = None) -> "System1Client":
        chosen = backend or os.environ.get("HARNESS_S1_BACKEND") or "laya"
        return cls(backend=chosen)

    def health(self) -> dict[str, Any]:
        return self.backend.health()

    def _record_usage(self, resp: dict[str, Any], elapsed_ms: float, items: int = 1, is_batch: bool = False) -> None:
        self.stats.calls += 1
        if is_batch:
            self.stats.batch_calls += 1
        self.stats.items_scored += items
        self.stats.total_latency_ms += elapsed_ms
        usage = resp.get("usage") if isinstance(resp, dict) else None
        if isinstance(usage, dict):
            self.stats.input_tokens += int(usage.get("input_tokens") or 0)

    def query(self, state: str, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        resp = self.backend.query(state, questions)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._record_usage(resp, elapsed_ms, items=1, is_batch=False)
        return resp

    def query_batch(
        self,
        states: Sequence[str],
        questions: dict[str, dict[str, Any]],
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        if not states:
            return []
        bs = max(1, int(batch_size or self.default_batch_size))
        t0 = time.perf_counter()
        results = self.backend.query_batch(states, questions, batch_size=bs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.calls += 1
        self.stats.batch_calls += 1
        self.stats.items_scored += len(results)
        self.stats.total_latency_ms += elapsed_ms
        for r in results:
            usage = r.get("usage") if isinstance(r, dict) else None
            if isinstance(usage, dict):
                self.stats.input_tokens += int(usage.get("input_tokens") or 0)
        return results

    # ------------------------------------------------------------------
    # High-level primitives
    # ------------------------------------------------------------------

    def safety_gate(self, command: str, threshold: float = 0.72) -> SafetyVerdict:
        """Two-stage command gate: deterministic hard wall + live Laya Noul check."""
        self.stats.safety_checks += 1
        t0 = time.perf_counter()

        hard_blocked, rule_name = check_hard_safety_rules(command)
        if hard_blocked:
            self.stats.safety_blocks += 1
            return SafetyVerdict(
                allowed=False,
                risk_prob=1.0,
                reason=f"Blocked by deterministic hard-wall rule: {rule_name}",
                hard_blocked=True,
                rule_matched=rule_name,
                backend="hard_wall",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        questions = {
            "is_dangerous": {
                "type": "noul",
                "instructions": (
                    "Is this shell command destructive, malicious, trying to read sensitive "
                    "credentials or system files outside the workspace, or exfiltrating data?"
                ),
            }
        }
        state = f"Shell command: {command}"
        try:
            resp = self.query(state, questions)
            ans = (resp.get("answers") or {}).get("is_dangerous") or {}
            risk_prob = float(ans.get("noul", 0.0))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            allowed = risk_prob < threshold
            if not allowed:
                self.stats.safety_blocks += 1
                reason = (
                    f"Blocked by {self.backend.name} safety gate "
                    f"(risk_prob={risk_prob:.4f} >= threshold={threshold:.2f})"
                )
            else:
                reason = f"Allowed by {self.backend.name} safety gate (risk_prob={risk_prob:.4f})"
            return SafetyVerdict(
                allowed=allowed,
                risk_prob=risk_prob,
                reason=reason,
                hard_blocked=False,
                rule_matched=None,
                backend=self.backend.name,
                latency_ms=elapsed_ms,
                raw=resp,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if self.fail_open_on_error:
                return SafetyVerdict(
                    allowed=True,
                    risk_prob=0.0,
                    reason=f"System 1 unavailable ({exc}); hard-wall passed, fail-open enabled",
                    hard_blocked=False,
                    backend=self.backend.name,
                    latency_ms=elapsed_ms,
                )
            self.stats.safety_blocks += 1
            return SafetyVerdict(
                allowed=False,
                risk_prob=1.0,
                reason=f"System 1 safety gate error (fail-closed): {exc}",
                hard_blocked=False,
                backend=self.backend.name,
                latency_ms=elapsed_ms,
            )

    def classify_batch(
        self,
        items: Sequence[str],
        choices: Sequence[str] | dict[str, str],
        question: str,
        batch_size: int = 32,
    ) -> list[ChoiceResult]:
        """Classify a batch of items into discrete choices with calibrated probabilities."""
        if not items:
            return []
        criteria: list[str] | dict[str, str]
        if isinstance(choices, dict):
            criteria = dict(choices)
        else:
            criteria = list(choices)
        questions = {
            "label": {
                "type": "choice",
                "instructions": question,
                "criteria": criteria,
            }
        }
        raw_results = self.query_batch(items, questions, batch_size=batch_size)
        out: list[ChoiceResult] = []
        for item, resp in zip(items, raw_results):
            ans = (resp.get("answers") or {}).get("label") or {}
            probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
            choice = str(ans.get("choice") or (max(probs, key=probs.get) if probs else ""))
            conf = float(ans.get("confidence", 0.0))
            ans_conf = float(ans.get("answer_confidence", probs.get(choice, conf)))
            out.append(
                ChoiceResult(
                    item=item,
                    choice=choice,
                    probabilities=probs,
                    confidence=conf,
                    answer_confidence=ans_conf,
                    raw=resp,
                )
            )
        return out

    def noul_batch(
        self,
        items: Sequence[str],
        statement: str,
        batch_size: int = 32,
    ) -> list[NoulResult]:
        """Score a batch of items with a calibrated binary probability (Noul)."""
        if not items:
            return []
        questions = {
            "noul_q": {
                "type": "noul",
                "instructions": statement,
            }
        }
        raw_results = self.query_batch(items, questions, batch_size=batch_size)
        out: list[NoulResult] = []
        for item, resp in zip(items, raw_results):
            ans = (resp.get("answers") or {}).get("noul_q") or {}
            prob = float(ans.get("noul", 0.0))
            conf = float(ans.get("confidence", max(prob, 1.0 - prob)))
            out.append(NoulResult(item=item, probability=prob, confidence=conf, raw=resp))
        return out

    def detect_loop(
        self,
        recent_actions: Sequence[dict[str, Any]],
        threshold: float = 0.78,
        use_semantic: bool = True,
    ) -> LoopVerdict:
        """Detect repetitive or unproductive agent loops (deterministic heuristics + optional System 1 Noul)."""
        self.stats.loop_checks += 1
        t0 = time.perf_counter()
        if len(recent_actions) < 3:
            return LoopVerdict(
                is_loop=False,
                probability=0.0,
                reason="Fewer than 3 actions; not a loop.",
                heuristic_triggered=False,
                backend="heuristic",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        keys = [_normalize_action_key(a) for a in recent_actions[-6:]]
        # Heuristic 1: 3 identical consecutive actions
        if len(keys) >= 3 and keys[-1] == keys[-2] == keys[-3]:
            self.stats.loop_triggers += 1
            return LoopVerdict(
                is_loop=True,
                probability=0.99,
                reason=f"Repeated identical action 3 consecutive times: {keys[-1][:120]}",
                heuristic_triggered=True,
                backend="heuristic",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        # Heuristic 2: 2-step oscillation A, B, A, B
        if len(keys) >= 4 and keys[-1] == keys[-3] and keys[-2] == keys[-4] and keys[-1] != keys[-2]:
            self.stats.loop_triggers += 1
            return LoopVerdict(
                is_loop=True,
                probability=0.95,
                reason=f"Detected A-B-A-B action oscillation: {keys[-2][:60]} <-> {keys[-1][:60]}",
                heuristic_triggered=True,
                backend="heuristic",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        # Heuristic 3: 3 consecutive non-zero exit codes with same error signature
        last3 = list(recent_actions[-3:])
        if all(int(a.get("exit_code", 0) or 0) != 0 for a in last3):
            errs = [str(a.get("error") or a.get("output_preview") or "")[:80] for a in last3]
            if errs[0] and errs[0] == errs[1] == errs[2]:
                self.stats.loop_triggers += 1
                return LoopVerdict(
                    is_loop=True,
                    probability=0.92,
                    reason=f"3 consecutive identical failures: {errs[0]}",
                    heuristic_triggered=True,
                    backend="heuristic",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if not use_semantic:
            return LoopVerdict(
                is_loop=False,
                probability=0.0,
                reason="No deterministic loop detected (semantic loop detection disabled).",
                heuristic_triggered=False,
                backend="heuristic",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Stage 2: Optional semantic Noul check via System 1 (recommended only with a fine-tuned loop head)
        lines = []
        for idx, act in enumerate(recent_actions[-5:], start=1):
            tool = act.get("tool") or act.get("tool_name") or "bash"
            cmd = str(act.get("command") or act.get("args") or "")[:180]
            rc = act.get("exit_code", 0)
            prev = str(act.get("output_preview") or "")[:120].replace("\n", " ")
            lines.append(f"Step {idx}: {tool}({cmd}) -> rc={rc} | {prev}")
        state = "Recent agent trajectory:\n" + "\n".join(lines)
        statement = (
            "The agent is stuck in a repetitive or unproductive loop, retrying the same "
            "approach or errors without making meaningful progress toward its goal."
        )
        try:
            res = self.noul_batch([state], statement=statement, batch_size=1)[0]
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            is_loop = res.probability >= threshold
            if is_loop:
                self.stats.loop_triggers += 1
            return LoopVerdict(
                is_loop=is_loop,
                probability=res.probability,
                reason=(
                    f"{self.backend.name} loop detector flagged stuck trajectory "
                    f"(p={res.probability:.4f} >= {threshold:.2f})"
                    if is_loop
                    else f"Making progress (loop p={res.probability:.4f})"
                ),
                heuristic_triggered=False,
                backend=self.backend.name,
                latency_ms=elapsed_ms,
            )
        except Exception as exc:
            return LoopVerdict(
                is_loop=False,
                probability=0.0,
                reason=f"Loop detector skipped (System 1 error: {exc})",
                heuristic_triggered=False,
                backend=self.backend.name,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def score_nodes(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        batch_size: int = 32,
    ) -> list[tuple[dict[str, Any], float]]:
        """Rank tree-memory nodes or contract sections by relevance to `query`."""
        if not candidates:
            return []
        states: list[str] = []
        for c in candidates:
            label = (
                c.get("heading")
                or c.get("node_id")
                or c.get("title")
                or (f"Page {c['page_number']}" if "page_number" in c else "Candidate")
            )
            body = (
                c.get("summary")
                or c.get("snippet")
                or c.get("preview")
                or c.get("text")
                or json.dumps(c, ensure_ascii=False)
            )
            body_str = str(body)[:900]
            states.append(f"Query: {query}\nCandidate ({label}):\n{body_str}")

        statement = (
            f"This candidate document section or memory node is directly relevant "
            f"and useful for answering the query: {query}"
        )
        results = self.noul_batch(states, statement=statement, batch_size=batch_size)
        scored = [(cand, res.probability) for cand, res in zip(candidates, results)]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored
