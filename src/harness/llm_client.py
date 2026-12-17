"""OpenAI-compatible HTTP client for local Ollama / llama.cpp / vLLM / cloud LLMs.

Features:
- Zero heavy dependencies (stdlib `http.client` / `urllib.parse`).
- Native OpenAI tool-calling PLUS resilient fallback parser for tiny local models
  (3B-8B) that emit `<tool_call>...</tool_call>`, fenced JSON blocks, or fenced bash blocks.
- Tracks prompt tokens, completion tokens, server-reported cached prompt tokens,
  **exact prefix-match KV-cache hit ratio** across consecutive calls, peak context tokens,
  and wall-clock latency in ms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import os
import re
import time
from typing import Any, Callable, Sequence

from ._util import DEFAULT_MAX_HTTP_BYTES, validate_url


DEFAULT_MAX_LLM_RESPONSE_BYTES: int = DEFAULT_MAX_HTTP_BYTES  # 16 MiB bounded response read


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    parse_mode: str = "native"  # native | xml_tag | json_fence | bash_fence


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: int
    completion_tokens: int
    cached_prompt_tokens: int
    prefix_match_ratio: float
    prefix_match_chars: int
    total_prompt_chars: int
    latency_ms: float
    model: str
    finish_reason: str | None = None
    raw: dict[str, Any] | None = None


@dataclass
class LLMStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    peak_context_tokens: int = 0
    peak_prompt_chars: int = 0
    total_latency_ms: float = 0.0
    prefix_match_ratios: list[float] = field(default_factory=list)

    @property
    def mean_prefix_match_ratio(self) -> float:
        if not self.prefix_match_ratios:
            return 0.0
        return sum(self.prefix_match_ratios) / len(self.prefix_match_ratios)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "peak_context_tokens": self.peak_context_tokens,
            "peak_prompt_chars": self.peak_prompt_chars,
            "mean_prefix_match_ratio": round(self.mean_prefix_match_ratio, 4),
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


# ---------------------------------------------------------------------------
# Fallback tool-call parsers for small 3B-8B local models
# ---------------------------------------------------------------------------

_RE_XML_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_RE_FENCED_JSON = re.compile(r"```(?:json|tool_call|tool)\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
# Line-anchored bash fences: the opening fence must start a line and be followed by a newline, and the
# closing fence must be a line consisting only of ``` (optionally indented). Backticks INSIDE a command
# (heredocs containing markdown, `cmd` substitutions, inline ```...``` mid-line) no longer terminate the
# block early.
_RE_FENCED_BASH = re.compile(
    r"(?m)^[ \t]{0,3}```(?:bash|sh|shell)[ \t]*\r?\n(.*?)^[ \t]{0,3}```[ \t]*\r?$",
    re.DOTALL | re.IGNORECASE,
)
_RE_ANY_FENCE_BLOCK = re.compile(r"(?ms)^[ \t]{0,3}```[^\n]*\n.*?^[ \t]{0,3}```[ \t]*\r?$")
_RE_FENCE_OPEN_BASH = re.compile(r"^[ \t]{0,3}```(?:bash|sh|shell)[ \t]*\r?$", re.IGNORECASE)
_RE_FENCE_OPEN_INFO = re.compile(r"^[ \t]{0,3}```[ \t]*[A-Za-z0-9_+.#-]+[^`]*\r?$")
_RE_FENCE_CLOSE = re.compile(r"^[ \t]{0,3}```[ \t]*\r?$")


@dataclass(frozen=True)
class FenceMatch:
    """`re.Match`-like result for a bash fence found by `find_bash_fences`."""

    _start: int
    _end: int
    command: str

    def start(self) -> int:
        return self._start

    def end(self) -> int:
        return self._end

    def group(self, idx: int = 0) -> str:
        return self.command


def find_bash_fences(text: str) -> list[FenceMatch]:
    """Find line-anchored ```bash/sh/shell fences, honoring nested info-string fences.

    A heredoc inside the bash block may itself contain markdown such as ```python ... ``` (e.g.
    writing a README). Inner fences that open with an info string increase nesting depth, and a
    bare ``` closes the innermost open fence, so the bash block only ends at its own closing fence.
    """
    src = text or ""
    results: list[FenceMatch] = []
    lines = src.splitlines(keepends=True)
    offsets: list[int] = []
    pos = 0
    for ln in lines:
        offsets.append(pos)
        pos += len(ln)
    i = 0
    n = len(lines)
    while i < n:
        if not _RE_FENCE_OPEN_BASH.match(lines[i].rstrip("\n")):
            i += 1
            continue
        start_off = offsets[i]
        body_start = i + 1
        depth = 1
        j = body_start
        close_idx = -1
        while j < n:
            raw = lines[j].rstrip("\n")
            if _RE_FENCE_CLOSE.match(raw):
                depth -= 1
                if depth == 0:
                    close_idx = j
                    break
            elif _RE_FENCE_OPEN_INFO.match(raw):
                depth += 1
            j += 1
        if close_idx == -1:
            break  # unterminated fence: not an executable block
        body = "".join(lines[body_start:close_idx])
        end_off = offsets[close_idx] + len(lines[close_idx].rstrip("\r\n"))
        results.append(FenceMatch(start_off, end_off, body))
        i = close_idx + 1
    return results


def _safe_json_loads(raw: str) -> Any | None:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt recovery for trailing commas
        cleaned = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


_SINGLE_TOOL_BASH_ALIASES = frozenset(
    {"execute", "shell", "sh", "run", "cmd", "command", "terminal", "bash_exec", "run_command", "run_bash"}
)


def _coerce_tool_call_obj(
    obj: Any,
    idx: int,
    parse_mode: str,
    allowed_tools: set[str] | None = None,
) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()

    args = obj.get("arguments")
    if args is None:
        args = obj.get("args")
    if args is None:
        args = obj.get("parameters")
    if args is None:
        # Flat dict fallback: e.g. {"tool": "bash", "command": "ls"}
        args = {k: v for k, v in obj.items() if k not in ("name", "tool", "tool_name", "id", "type")}
    if isinstance(args, str):
        parsed = _safe_json_loads(args)
        args = parsed if isinstance(parsed, dict) else {"raw": args}
    if not isinstance(args, dict):
        args = {}

    if allowed_tools is not None and name not in allowed_tools:
        # In pure 1-tool `bash` mode, small 3B-7B models occasionally put a shell verb or alias
        # (`Execute`, `shell`, `cat`, `grep`, etc.) in `name` while supplying a valid
        # `{"command": "..."}` payload. Normalize cleanly to `bash` (excluding legacy `expand`).
        if (
            len(allowed_tools) == 1
            and "bash" in allowed_tools
            and name.lower() != "expand"
            and isinstance(args.get("command"), str)
            and args["command"].strip()
        ):
            name = "bash"
        else:
            return None

    return ToolCall(
        id=str(obj.get("id") or f"tc_{parse_mode}_{idx}"),
        name=name,
        arguments=args,
        parse_mode=parse_mode,
    )


def parse_fallback_tool_calls(
    content: str,
    allowed_tools: Sequence[str] | None = None,
    allow_bash_fence_fallback: bool = True,
    prefer_bash_fence: bool = False,
    first_bash_only: bool = False,
) -> list[ToolCall]:
    """Parse `<tool_call>`, fenced JSON, or fenced bash tool invocations from text."""
    text = content or ""
    allowed_set = set(allowed_tools) if allowed_tools is not None else None
    calls: list[ToolCall] = []

    def _final_answer_outside_fences() -> bool:
        # Legacy (non text-bash) mode only: a FINAL_ANSWER marker in PROSE means the model is done.
        # A FINAL_ANSWER string inside a command (e.g. `grep FINAL_ANSWER log.txt`) never counts.
        if "FINAL_ANSWER" not in text:
            return False
        return "FINAL_ANSWER" in _RE_ANY_FENCE_BLOCK.sub("", text)

    def _extract_bash_fences(suppress_on_final_answer: bool) -> list[ToolCall]:
        if not (
            allow_bash_fence_fallback
            and (allowed_set is None or "bash" in allowed_set)
        ):
            return []
        if suppress_on_final_answer and _final_answer_outside_fences():
            return []
        found: list[ToolCall] = []
        for idx, match in enumerate(find_bash_fences(text), start=1):
            cmd = match.group(1).strip()
            if cmd:
                found.append(
                    ToolCall(
                        id=f"tc_bash_fence_{idx}",
                        name="bash",
                        arguments={"command": cmd},
                        parse_mode="bash_fence",
                    )
                )
                if first_bash_only:
                    break
        return found

    if prefer_bash_fence:
        # Text-based bash protocol: a bash fence is the action. Never suppress it because the
        # command (or its prose) mentions FINAL_ANSWER.
        bash_calls = _extract_bash_fences(suppress_on_final_answer=False)
        if bash_calls:
            return bash_calls

    # 1. XML <tool_call>...</tool_call>
    for idx, match in enumerate(_RE_XML_TOOL_CALL.finditer(text), start=1):
        obj = _safe_json_loads(match.group(1))
        tc = _coerce_tool_call_obj(obj, idx, "xml_tag", allowed_set)
        if tc is not None:
            calls.append(tc)
    if calls:
        return calls

    # 2. Fenced JSON / tool_call blocks
    for idx, match in enumerate(_RE_FENCED_JSON.finditer(text), start=1):
        obj = _safe_json_loads(match.group(1))
        if isinstance(obj, list):
            for sub_i, sub_obj in enumerate(obj, start=1):
                tc = _coerce_tool_call_obj(sub_obj, idx * 10 + sub_i, "json_fence", allowed_set)
                if tc is not None:
                    calls.append(tc)
        else:
            tc = _coerce_tool_call_obj(obj, idx, "json_fence", allowed_set)
            if tc is not None:
                calls.append(tc)
    if calls:
        return calls

    # 3. Standalone top-level JSON object in content
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        obj = _safe_json_loads(stripped)
        tc = _coerce_tool_call_obj(obj, 1, "json_fence", allowed_set)
        if tc is not None:
            return [tc]

    # 3b. Embedded JSON tool-call object(s) preceded/followed by prose (strictly matching allowed_set)
    if allowed_set:
        decoder = json.JSONDecoder()
        pos = 0
        idx = 0
        while pos < len(text):
            brace = text.find("{", pos)
            if brace == -1:
                break
            try:
                obj, end_pos = decoder.raw_decode(text, brace)
            except json.JSONDecodeError:
                pos = brace + 1
                continue
            pos = max(brace + 1, end_pos)
            idx += 1
            tc = _coerce_tool_call_obj(obj, idx, "json_fence", allowed_set)
            if tc is not None:
                calls.append(tc)
        if calls:
            return calls

    # 4. Fenced bash fallback (only when `bash` is allowed and no prose final answer marker)
    return _extract_bash_fences(suppress_on_final_answer=True)


# ---------------------------------------------------------------------------
# Prefix-match KV-cache calculation
# ---------------------------------------------------------------------------


def canonicalize_prompt(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Deterministic prompt serialization for measuring exact KV-cache prefix stability."""
    parts: list[str] = []
    if tools:
        parts.append("<tools>\n" + json.dumps(tools, sort_keys=True, ensure_ascii=False))
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls")
        block = f"<{role}>\n{content}"
        if tcs:
            block += "\n" + json.dumps(tcs, sort_keys=True, ensure_ascii=False)
        parts.append(block)
    return "\n\n".join(parts)


def common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# HTTP transport (stdlib only)
# ---------------------------------------------------------------------------


def _post_chat_completions(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    max_response_bytes: int = DEFAULT_MAX_LLM_RESPONSE_BYTES,
) -> dict[str, Any]:
    # Scheme/host validation: https anywhere, cleartext http ONLY to loopback (prevents leaking the
    # bearer API key over plaintext to a LAN/remote host and SSRF to arbitrary schemes).
    parsed = validate_url(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"
    if parsed.query:
        path = f"{path}?{parsed.query}"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    req_headers.update(headers)

    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.request("POST", path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw_bytes = resp.read(int(max_response_bytes) + 1)
        if len(raw_bytes) > int(max_response_bytes):
            raise RuntimeError(
                f"LLM response from {host} exceeded {int(max_response_bytes)} byte limit"
            )
        raw = raw_bytes.decode("utf-8", errors="replace")
        if resp.status >= 400:
            raise RuntimeError(f"LLM HTTP {resp.status} from {url}: {raw[:500]}")
        return json.loads(raw)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# OpenAICompatibleClient
# ---------------------------------------------------------------------------


def _is_transient_llm_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, http.client.HTTPException, OSError)):
        return True
    msg = str(exc)
    if "LLM HTTP 5" in msg or "LLM HTTP 429" in msg:
        return True
    return False


class OpenAICompatibleClient:
    """OpenAI-compatible chat completions client with tool fallback & KV-cache tracking."""

    def __init__(
        self,
        model: str = "qwen2.5:3b",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        allow_bash_fence_fallback: bool = True,
        max_retries: int = 2,
        retry_backoff_s: float = 2.0,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
        max_response_bytes: int = DEFAULT_MAX_LLM_RESPONSE_BYTES,
    ) -> None:
        self.model = model
        self.base_url = (
            base_url
            or os.environ.get("HARNESS_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        ).rstrip("/")
        self.max_response_bytes = max(1024, int(max_response_bytes))
        if transport is None:
            # Fail fast on an unsafe endpoint (cleartext non-loopback http / unsupported scheme)
            validate_url(self.base_url)
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("HARNESS_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "ollama")
        )
        self.timeout_s = float(timeout_s)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.allow_bash_fence_fallback = allow_bash_fence_fallback
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = max(0.0, float(retry_backoff_s))
        self._transport = transport or self._default_transport

        self.stats = LLMStats()
        self._last_prompt_str: str | None = None

    def _default_transport(
        self, url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float
    ) -> dict[str, Any]:
        return _post_chat_completions(
            url, payload, headers, timeout_s, max_response_bytes=self.max_response_bytes
        )

    def reset_tracking(self) -> None:
        self.stats = LLMStats()
        self._last_prompt_str = None

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        fallback_allowed_tools: Sequence[str] | None = None,
        prefer_bash_fence: bool = False,
        first_bash_only: bool = False,
    ) -> LLMResponse:
        prompt_str = canonicalize_prompt(messages, tools)
        total_prompt_chars = len(prompt_str)
        if self._last_prompt_str is None:
            prefix_match_chars = 0
            prefix_match_ratio = 0.0
        else:
            prefix_match_chars = common_prefix_len(self._last_prompt_str, prompt_str)
            denom = max(1, len(self._last_prompt_str))
            prefix_match_ratio = min(1.0, prefix_match_chars / denom)
            self.stats.prefix_match_ratios.append(prefix_match_ratio)
        self._last_prompt_str = prompt_str

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        t0 = time.perf_counter()
        raw: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self._transport(url, payload, headers, self.timeout_s)
                break
            except Exception as exc:
                if attempt >= self.max_retries or not _is_transient_llm_error(exc):
                    raise
                if self.retry_backoff_s > 0:
                    time.sleep(self.retry_backoff_s * (attempt + 1))
        assert raw is not None
        latency_ms = (time.perf_counter() - t0) * 1000.0

        choices = raw.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        content = message.get("content") or ""
        finish_reason = first.get("finish_reason")

        allowed_tool_names: list[str] | None = None
        if tools:
            allowed_tool_names = [
                t["function"]["name"]
                for t in tools
                if isinstance(t, dict) and isinstance(t.get("function"), dict) and "name" in t["function"]
            ]
        elif fallback_allowed_tools is not None:
            allowed_tool_names = list(fallback_allowed_tools)

        # Parse native OpenAI tool_calls first
        parsed_calls: list[ToolCall] = []
        native_calls = message.get("tool_calls") or []
        for idx, tc in enumerate(native_calls, start=1):
            fn = tc.get("function") or {}
            fname = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                args_dict = _safe_json_loads(raw_args)
                if not isinstance(args_dict, dict):
                    args_dict = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                args_dict = {}
            if fname:
                if (
                    allowed_tool_names == ["bash"]
                    and fname != "bash"
                    and fname.lower() != "expand"
                    and isinstance(args_dict.get("command"), str)
                    and args_dict["command"].strip()
                ):
                    fname = "bash"
                parsed_calls.append(
                    ToolCall(
                        id=str(tc.get("id") or f"tc_native_{idx}"),
                        name=fname,
                        arguments=args_dict,
                        parse_mode="native",
                    )
                )

        # Fallback XML / JSON / bash-fence parser when small models skip native tool_calls
        if not parsed_calls and content:
            parsed_calls = parse_fallback_tool_calls(
                content,
                allowed_tools=allowed_tool_names,
                allow_bash_fence_fallback=self.allow_bash_fence_fallback,
                prefer_bash_fence=prefer_bash_fence,
                first_bash_only=first_bash_only,
            )

        usage = raw.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or max(1, total_prompt_chars // 4))
        completion_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
        details = usage.get("prompt_tokens_details") or {}
        cached_prompt_tokens = int(
            details.get("cached_tokens")
            or usage.get("cached_prompt_tokens")
            or usage.get("cache_read_input_tokens")
            or 0
        )

        # Update cumulative stats
        self.stats.calls += 1
        self.stats.prompt_tokens += prompt_tokens
        self.stats.completion_tokens += completion_tokens
        self.stats.cached_prompt_tokens += cached_prompt_tokens
        self.stats.peak_context_tokens = max(self.stats.peak_context_tokens, prompt_tokens)
        self.stats.peak_prompt_chars = max(self.stats.peak_prompt_chars, total_prompt_chars)
        self.stats.total_latency_ms += latency_ms

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_prompt_tokens=cached_prompt_tokens,
            prefix_match_ratio=prefix_match_ratio,
            prefix_match_chars=prefix_match_chars,
            total_prompt_chars=total_prompt_chars,
            latency_ms=latency_ms,
            model=str(raw.get("model") or self.model),
            finish_reason=finish_reason,
            raw=raw,
        )
