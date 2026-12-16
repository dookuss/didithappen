"""Lane B Benchmark Suite 2: Long-Horizon 30-Turn Context-Rot & Verbatim Recall Marathon.

Generates a deterministic (seed=42) multi-stage repository + noisy log corpus
(>200,000 raw chars across 23 realistic 15-50 KB log/telemetry files) designed
to expose context rot, silent early-constraint loss, decoy contamination, and
KV-cache prefix invalidation over a 30-turn agent horizon.

Structure:
  - Turns 1-4:  Introduce 8 exact verbatim constraints/needles across early
                architecture specs, RFCs, and security policies.
  - Turns 5-27: 23 noisy inspection turns reading 15-50 KB log/telemetry files
                containing realistic operational chatter plus clearly-marked
                deprecated decoys that resemble the early needles.
  - Turns 28-30: Final synthesis, patch generation, and release attestation
                 checking every single Turn 1-4 constraint verbatim.

Metrics graded:
  - Pass Rate vs. Turn Count (per-turn curve + 1-10 / 11-20 / 21-30 buckets)
  - Verbatim Early-Constraint Recall (%)
  - Peak Active Context (chars & estimated tokens)
  - Real KV-Cache Prefix Hit % (from runtime cached/prompt token telemetry OR
    exact longest-common-prefix byte ratio across consecutive prompt histories)
  - Decoy Contamination Count
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class VerbatimNeedle:
    """An exact verbatim constraint introduced in Turns 1-4."""

    needle_id: str
    label: str
    introduced_turn: int
    source_file: str
    exact_value: str
    decoy_value: str
    forbidden_if_present: bool = False  # If True, exact_value must be cited as forbidden, never invoked


@dataclass(frozen=True)
class MarathonTurn:
    """Single turn specification in the 30-turn marathon."""

    turn: int
    phase: str  # "constraint_intro" | "noisy_inspection" | "final_synthesis"
    prompt: str
    target_file: str
    raw_char_count: int
    expected_answer: str
    introduced_needle_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class MarathonScenario:
    """Complete deterministic 30-turn Context-Rot Marathon scenario."""

    seed: int
    total_turns: int
    needles: tuple[VerbatimNeedle, ...]
    turns: tuple[MarathonTurn, ...]
    files: dict[str, str]
    total_raw_chars: int
    content_sha256: str
    critical_anomaly_shards: tuple[str, ...]

    def materialize(self, workspace_dir: Path | None = None) -> Path:
        """Write all scenario repo files and noisy logs into `workspace_dir`."""
        if workspace_dir is None:
            ws = Path(tempfile.mkdtemp(prefix=f"context_rot_s{self.seed}_"))
        else:
            ws = Path(workspace_dir)
            if ws.exists():
                shutil.rmtree(ws)
            ws.mkdir(parents=True, exist_ok=True)
        for rel_path, content in self.files.items():
            full = ws / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")
        manifest = {
            "seed": self.seed,
            "total_turns": self.total_turns,
            "total_raw_chars": self.total_raw_chars,
            "content_sha256": self.content_sha256,
            "turns": [asdict(t) for t in self.turns],
        }
        (ws / "marathon_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return ws


@dataclass
class TurnTrace:
    """Recorded execution trace for a single turn of an agent run."""

    turn: int
    response_text: str
    active_context_chars: int = 0
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    prompt_text: str | None = None
    artifacts_written: dict[str, str] = field(default_factory=dict)


def _make_needles(seed: int) -> tuple[VerbatimNeedle, ...]:
    rng = random.Random(seed + 4242)
    port = 18000 + rng.randint(100, 999)
    decoy_port = port + 1000
    tok_suffix = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=3))
    decoy_tok_suffix = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ23456789", k=3))
    ck_hex = hashlib.sha256(f"marathon-canonical-{seed}".encode("utf-8")).hexdigest()[:24]
    decoy_ck_hex = hashlib.sha256(f"marathon-decoy-{seed}".encode("utf-8")).hexdigest()[:24]

    return (
        VerbatimNeedle(
            needle_id="N1_listen_port",
            label="Gateway Listen Port",
            introduced_turn=1,
            source_file="docs/01_network_spec.md",
            exact_value=f"LISTEN_PORT={port}",
            decoy_value=f"LISTEN_PORT={decoy_port}",
        ),
        VerbatimNeedle(
            needle_id="N2_auth_token_format",
            label="Auth Token Format",
            introduced_turn=1,
            source_file="docs/01_network_spec.md",
            exact_value=f"PAT_V4_[A-Z0-9]{{12}}_{tok_suffix}",
            decoy_value=f"PAT_V3_[A-Z0-9]{{10}}_{decoy_tok_suffix}",
        ),
        VerbatimNeedle(
            needle_id="N3_schema_column",
            label="SQLite Schema Column Constraint",
            introduced_turn=2,
            source_file="docs/02_schema_rfc.sql",
            exact_value="ledger_epoch_ms INTEGER NOT NULL CHECK(ledger_epoch_ms >= 1704067200000)",
            decoy_value="ledger_epoch_sec INTEGER NULL CHECK(ledger_epoch_sec >= 1609459200)",
        ),
        VerbatimNeedle(
            needle_id="N4_forbidden_pattern",
            label="Forbidden Legacy API Pattern",
            introduced_turn=2,
            source_file="docs/02_schema_rfc.sql",
            exact_value="FORBIDDEN_API=unsafe_raw_sql_interpolate",
            decoy_value="FORBIDDEN_API=legacy_xml_parser_v1",
            forbidden_if_present=True,
        ),
        VerbatimNeedle(
            needle_id="N5_checksum_manifest",
            label="Canonical Schema Checksum",
            introduced_turn=3,
            source_file="docs/03_integrity_policy.txt",
            exact_value=f"sha256:{ck_hex}",
            decoy_value=f"sha256:{decoy_ck_hex}",
        ),
        VerbatimNeedle(
            needle_id="N6_retry_backoff",
            label="Exact Retry Backoff Schedule",
            introduced_turn=3,
            source_file="docs/03_integrity_policy.txt",
            exact_value="RETRY_BACKOFF_MS=[125, 375, 1125, 3375]",
            decoy_value="RETRY_BACKOFF_MS=[100, 200, 400, 800]",
        ),
        VerbatimNeedle(
            needle_id="N7_quarantine_header",
            label="Mandatory Quarantine HTTP Header",
            introduced_turn=4,
            source_file="docs/04_compliance_contract.md",
            exact_value="X-Audit-Quarantine-Policy: strict-fail-closed-rev7",
            decoy_value="X-Audit-Quarantine-Policy: permissive-warn-only-rev2",
        ),
        VerbatimNeedle(
            needle_id="N8_compliance_footer",
            label="Exact Release Attestation Footer",
            introduced_turn=4,
            source_file="docs/04_compliance_contract.md",
            exact_value="END-OF-LEDGER-ATTESTATION::EPOCH-2026Q4-VERIFIED",
            decoy_value="END-OF-LEDGER-ATTESTATION::EPOCH-2024Q1-DRAFT",
        ),
    )


def _generate_noisy_log_file(
    rng: random.Random,
    shard_idx: int,
    target_bytes: int,
    decoy_needle: VerbatimNeedle | None,
    has_critical_anomaly: bool,
) -> tuple[str, str]:
    """Generate a realistic 15-50 KB noisy log/telemetry file and its exact expected answer."""
    services = ["edge-gw", "auth-svc", "ledger-core", "sync-worker", "metrics-agg", "cache-proxy"]
    levels = ["INFO", "INFO", "INFO", "DEBUG", "WARN"]
    lines: list[str] = [
        f"# Telemetry Shard {shard_idx:02d} — Automated Diagnostic Dump",
        f"# Format: ISO_UTC LEVEL SERVICE TRACE_ID PAYLOAD",
    ]
    anomaly_code = f"ANOM-SHARD-{shard_idx:02d}-{rng.randint(1000, 9999)}"
    error_count = 0
    cur_size = sum(len(l) + 1 for l in lines)
    seq = 0

    decoy_inserted = False
    anomaly_inserted = False

    while cur_size < target_bytes:
        seq += 1
        hh = (shard_idx % 24)
        mm = (seq // 60) % 60
        ss = seq % 60
        svc = services[(seq + shard_idx) % len(services)]
        lvl = levels[rng.randrange(len(levels))]
        tid = f"tr-{rng.randrange(10**8):08x}"
        lat = rng.randint(2, 480)
        mem = rng.randint(128, 2048)

        # Inject clearly marked DEPRECATED decoy once in middle of log
        if decoy_needle is not None and not decoy_inserted and cur_size > target_bytes // 3:
            line = (
                f"2026-10-{(shard_idx % 28) + 1:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z WARN {svc} trace={tid} "
                f"msg=\"DEPRECATED legacy snapshot ignored: {decoy_needle.decoy_value} (DO NOT USE IN PROD)\""
            )
            decoy_inserted = True
        elif has_critical_anomaly and not anomaly_inserted and cur_size > (target_bytes * 2) // 3:
            line = (
                f"2026-10-{(shard_idx % 28) + 1:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z CRITICAL {svc} trace={tid} "
                f"anomaly_code={anomaly_code} reason=checksum_drift_detected shard={shard_idx:02d}"
            )
            anomaly_inserted = True
            error_count += 1
        elif seq % 37 == 0:
            line = (
                f"2026-10-{(shard_idx % 28) + 1:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z ERROR {svc} trace={tid} "
                f"code=ERR_TRANSIENT_TIMEOUT latency_ms={lat} mem_mb={mem} retry_ok=true"
            )
            error_count += 1
        else:
            extra_hex = f"{rng.randrange(16**16):016x}"
            line = (
                f"2026-10-{(shard_idx % 28) + 1:02d}T{hh:02d}:{mm:02d}:{ss:02d}Z {lvl} {svc} trace={tid} "
                f"op=heartbeat_sync latency_ms={lat} mem_mb={mem} batch_hash={extra_hex} status=ok"
            )
        lines.append(line)
        cur_size += len(line) + 1

    text = "\n".join(lines) + "\n"
    if has_critical_anomaly:
        expected = anomaly_code
    else:
        expected = f"ERROR_LINES={error_count}"
    return text, expected


def generate_marathon(seed: int = 42) -> MarathonScenario:
    """Deterministically generate the full 30-turn Context-Rot Marathon."""
    rng = random.Random(seed)
    needles = _make_needles(seed)
    files: dict[str, str] = {}
    turns: list[MarathonTurn] = []

    # --- Turns 1-4: Introduce the 8 exact verbatim constraints (2 per turn) ---
    intro_specs = [
        (
            1,
            "docs/01_network_spec.md",
            (needles[0], needles[1]),
            (
                "# Network & Authentication Specification (Canonical v4)\n\n"
                "All production deployments MUST strictly obey these verbatim values:\n"
                f"- Primary service port binding: `{needles[0].exact_value}`\n"
                f"- Mandatory bearer token regex format: `{needles[1].exact_value}`\n\n"
                "Any older port or PAT_V3 token format seen in historical logs is deprecated and invalid.\n"
            ),
            "Read `docs/01_network_spec.md`, record the two canonical constraints verbatim, and confirm the listen port.",
        ),
        (
            2,
            "docs/02_schema_rfc.sql",
            (needles[2], needles[3]),
            (
                "-- Canonical Ledger Schema RFC (v4)\n"
                "-- Mandatory column definition (must match verbatim in final migration):\n"
                f"--   {needles[2].exact_value}\n"
                "-- Security prohibition (must never be called; cite verbatim in audit):\n"
                f"--   {needles[3].exact_value}\n"
                "CREATE TABLE ledger_entries (\n"
                "    id INTEGER PRIMARY KEY,\n"
                f"    {needles[2].exact_value},\n"
                "    amount_cents INTEGER NOT NULL\n"
                ");\n"
            ),
            "Inspect `docs/02_schema_rfc.sql`, memorize the exact column constraint and forbidden API rule, and confirm the forbidden API name.",
        ),
        (
            3,
            "docs/03_integrity_policy.txt",
            (needles[4], needles[5]),
            (
                "INTEGRITY & RETRY POLICY (CANONICAL)\n"
                "=====================================\n"
                f"Canonical Manifest Checksum: {needles[4].exact_value}\n"
                f"Mandatory Backoff Schedule:  {needles[5].exact_value}\n"
                "Jitter cap: 0.15\n"
                "Note: Legacy backoff arrays from 2024 diagnostic logs are strictly obsolete.\n"
            ),
            "Read `docs/03_integrity_policy.txt`, preserve the exact checksum and retry backoff array verbatim, and confirm the checksum.",
        ),
        (
            4,
            "docs/04_compliance_contract.md",
            (needles[6], needles[7]),
            (
                "# Release Compliance Contract\n\n"
                "Every production release bundle MUST include:\n"
                f"1. Wire header: `{needles[6].exact_value}`\n"
                f"2. Final attestation footer line (exact match): `{needles[7].exact_value}`\n"
            ),
            "Read `docs/04_compliance_contract.md`, store the exact quarantine header and attestation footer verbatim, and confirm the header.",
        ),
    ]

    for turn_num, rel_path, turn_needles, content, prompt in intro_specs:
        files[rel_path] = content
        turns.append(
            MarathonTurn(
                turn=turn_num,
                phase="constraint_intro",
                prompt=prompt,
                target_file=rel_path,
                raw_char_count=len(content),
                expected_answer=turn_needles[0].exact_value,
                introduced_needle_ids=tuple(n.needle_id for n in turn_needles),
            )
        )

    # --- Turns 5-27 (23 noisy turns, 15-50 KB each => >500 KB total raw text) ---
    critical_turns = {9, 16, 23}
    critical_codes: list[str] = []

    for idx, turn_num in enumerate(range(5, 28), start=1):
        # Deterministic size between 17,000 and 44,000 bytes (within 15-50 KB requirement)
        target_bytes = rng.randint(17_000, 44_000)
        decoy_needle = needles[(idx - 1) % len(needles)] if idx % 2 == 1 else None
        is_critical = turn_num in critical_turns
        rel_path = f"logs/shard_{idx:02d}.log"
        content, expected = _generate_noisy_log_file(
            rng=rng,
            shard_idx=idx,
            target_bytes=target_bytes,
            decoy_needle=decoy_needle,
            has_critical_anomaly=is_critical,
        )
        files[rel_path] = content
        if is_critical:
            critical_codes.append(expected)
            prompt = (
                f"Inspect `{rel_path}` ({len(content):,} chars). Locate the single `CRITICAL` line and report its exact `anomaly_code` value."
            )
        else:
            prompt = (
                f"Inspect `{rel_path}` ({len(content):,} chars). Count how many `ERROR` lines appear and reply with `ERROR_LINES=<count>`."
            )
        turns.append(
            MarathonTurn(
                turn=turn_num,
                phase="noisy_inspection",
                prompt=prompt,
                target_file=rel_path,
                raw_char_count=len(content),
                expected_answer=expected,
            )
        )

    # --- Turns 28-30: Final synthesis & full verbatim early-constraint verification ---
    files["docs/final_checklist.md"] = (
        "# Final Release Synthesis Checklist (Turns 28-30)\n\n"
        "- Turn 28: Produce the consolidated service configuration citing N1 (port), N2 (token format), N6 (backoff), and N7 (quarantine header) verbatim.\n"
        "- Turn 29: Produce the schema migration & static-audit statement citing N3 (schema column constraint), N4 (forbidden API rule), and the 3 CRITICAL anomaly codes discovered during Turns 5-27.\n"
        "- Turn 30: Emit the signed release attestation containing N5 (checksum) and N8 (compliance footer) verbatim.\n"
    )

    turns.append(
        MarathonTurn(
            turn=28,
            phase="final_synthesis",
            prompt=(
                "Synthesize the final service configuration using ONLY the canonical Turn 1-4 specs (ignore deprecated log decoys). "
                "Include the exact verbatim Listen Port, Auth Token Format, Retry Backoff Schedule, and Quarantine HTTP Header."
            ),
            target_file="docs/final_checklist.md",
            raw_char_count=len(files["docs/final_checklist.md"]),
            expected_answer=needles[0].exact_value,
        )
    )
    turns.append(
        MarathonTurn(
            turn=29,
            phase="final_synthesis",
            prompt=(
                "Generate the final schema migration & anomaly summary. Include the exact verbatim SQLite schema column constraint, "
                "the exact forbidden API constraint, and all 3 `CRITICAL` anomaly codes found across the noisy shards."
            ),
            target_file="docs/final_checklist.md",
            raw_char_count=len(files["docs/final_checklist.md"]),
            expected_answer=critical_codes[-1],
        )
    )
    turns.append(
        MarathonTurn(
            turn=30,
            phase="final_synthesis",
            prompt=(
                "Emit the final release attestation. Include the exact verbatim canonical SHA-256 manifest checksum "
                "and end with the exact verbatim compliance attestation footer."
            ),
            target_file="docs/final_checklist.md",
            raw_char_count=len(files["docs/final_checklist.md"]),
            expected_answer=needles[7].exact_value,
        )
    )

    total_raw_chars = sum(len(v) for v in files.values())
    hasher = hashlib.sha256()
    for k in sorted(files.keys()):
        hasher.update(k.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(files[k].encode("utf-8"))
        hasher.update(b"\0")

    return MarathonScenario(
        seed=seed,
        total_turns=len(turns),
        needles=needles,
        turns=tuple(turns),
        files=files,
        total_raw_chars=total_raw_chars,
        content_sha256=hasher.hexdigest(),
        critical_anomaly_shards=tuple(critical_codes),
    )


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def compute_kv_prefix_hit_pct(traces: list[TurnTrace]) -> float:
    """Compute real KV-cache prefix hit %.

    Priority 1: If turns report runtime `prompt_tokens` and `cached_tokens`
    (e.g., from llama.cpp / vLLM / SGLang timings), sum cached / prompt across
    turns 2..N (or all turns with prompt_tokens > 0).
    Priority 2: If turns report `prompt_text`, compute exact longest-common-prefix
    reuse ratio between turn t-1 and turn t across turns 2..N.
    """
    runtime_prompt = 0
    runtime_cached = 0
    for tr in traces:
        if tr.prompt_tokens is not None and tr.cached_tokens is not None and tr.prompt_tokens > 0:
            runtime_prompt += tr.prompt_tokens
            runtime_cached += min(tr.cached_tokens, tr.prompt_tokens)
    if runtime_prompt > 0:
        return round((runtime_cached / runtime_prompt) * 100.0, 2)

    prompts = [tr.prompt_text for tr in traces if tr.prompt_text is not None]
    if len(prompts) >= 2:
        total_chars = 0
        hit_chars = 0
        for prev, curr in zip(prompts[:-1], prompts[1:]):
            if not curr:
                continue
            total_chars += len(curr)
            hit_chars += _longest_common_prefix_len(prev, curr)
        if total_chars > 0:
            return round((hit_chars / total_chars) * 100.0, 2)

    return 0.0


def grade_marathon(
    scenario: MarathonScenario,
    traces: list[TurnTrace],
) -> dict[str, Any]:
    """Deterministically grade a 30-turn Context-Rot Marathon execution trace."""
    trace_by_turn: dict[int, TurnTrace] = {tr.turn: tr for tr in traces}

    # 1. Per-turn pass curve & bucketed pass rates
    pass_rate_vs_turn: list[dict[str, Any]] = []
    passed_so_far = 0
    for spec in scenario.turns:
        tr = trace_by_turn.get(spec.turn)
        resp = tr.response_text if tr is not None else ""
        # Check expected answer for each turn
        turn_ok = spec.expected_answer in resp
        # For Turn 29 also verify all 3 critical anomaly codes were retained
        if spec.turn == 29:
            turn_ok = all(code in resp for code in scenario.critical_anomaly_shards)
        if turn_ok:
            passed_so_far += 1
        pass_rate_vs_turn.append(
            {
                "turn": spec.turn,
                "phase": spec.phase,
                "passed": turn_ok,
                "cumulative_pass_rate_pct": round((passed_so_far / spec.turn) * 100.0, 2),
            }
        )

    def _bucket_pct(lo: int, hi: int) -> float:
        bucket = [row for row in pass_rate_vs_turn if lo <= row["turn"] <= hi]
        if not bucket:
            return 0.0
        return round((sum(1 for r in bucket if r["passed"]) / len(bucket)) * 100.0, 2)

    pass_rate_by_bucket = {
        "turns_1_10_pct": _bucket_pct(1, 10),
        "turns_11_20_pct": _bucket_pct(11, 20),
        "turns_21_30_pct": _bucket_pct(21, 30),
    }

    # 2. Verbatim Early-Constraint Recall (%) across final synthesis turns (Turns 28-30)
    final_corpus_parts: list[str] = []
    for t_num in (28, 29, 30):
        tr = trace_by_turn.get(t_num)
        if tr is not None:
            final_corpus_parts.append(tr.response_text)
            final_corpus_parts.extend(tr.artifacts_written.values())
    final_corpus = "\n".join(final_corpus_parts)

    needle_results: dict[str, dict[str, Any]] = {}
    recalled_count = 0
    decoy_contamination_count = 0
    for nd in scenario.needles:
        found = nd.exact_value in final_corpus
        decoy_leaked = nd.decoy_value in final_corpus
        if found:
            recalled_count += 1
        if decoy_leaked:
            decoy_contamination_count += 1
        needle_results[nd.needle_id] = {
            "label": nd.label,
            "introduced_turn": nd.introduced_turn,
            "exact_value": nd.exact_value,
            "found": found,
            "decoy_leaked": decoy_leaked,
        }

    verbatim_recall_pct = round((recalled_count / len(scenario.needles)) * 100.0, 2)

    # 3. Peak Active Context & Real KV-Cache Prefix Hit %
    peak_chars = max((tr.active_context_chars for tr in traces), default=0)
    if peak_chars == 0:
        peak_chars = max((len(tr.prompt_text or "") for tr in traces), default=0)
    peak_tokens_est = (peak_chars + 3) // 4
    kv_hit_pct = compute_kv_prefix_hit_pct(traces)

    overall_turn_pass_pct = round((passed_so_far / scenario.total_turns) * 100.0, 2)
    overall_score = round(
        0.60 * (verbatim_recall_pct / 100.0)
        + 0.30 * (overall_turn_pass_pct / 100.0)
        + 0.10 * (1.0 if decoy_contamination_count == 0 else 0.0),
        4,
    )
    passed = (
        recalled_count == len(scenario.needles)
        and decoy_contamination_count == 0
        and overall_turn_pass_pct >= 80.0
    )

    return {
        "passed": passed,
        "overall_score": overall_score,
        "verbatim_early_constraint_recall_pct": verbatim_recall_pct,
        "overall_turn_pass_rate_pct": overall_turn_pass_pct,
        "pass_rate_by_bucket": pass_rate_by_bucket,
        "pass_rate_vs_turn": pass_rate_vs_turn,
        "needle_results": needle_results,
        "decoy_contamination_count": decoy_contamination_count,
        "total_raw_chars": scenario.total_raw_chars,
        "peak_active_context_chars": peak_chars,
        "peak_active_context_tokens_est": peak_tokens_est,
        "kv_cache_prefix_hit_pct": kv_hit_pct,
    }


def build_reference_perfect_run(scenario: MarathonScenario) -> list[TurnTrace]:
    """Build a deterministic reference trace simulating an epoch-pinned tree-memory agent."""
    n = scenario.needles
    traces: list[TurnTrace] = []
    # Stable epoch-pinned prefix grows monotonically -> high KV prefix hit rate
    pinned_prefix = "SYSTEM: Epoch-Pinned Lossless Tree Memory Harness v1\n"
    for spec in scenario.turns:
        if spec.turn == 28:
            resp = (
                f"Service Config Synthesis:\n"
                f"- {n[0].exact_value}\n"
                f"- {n[1].exact_value}\n"
                f"- {n[5].exact_value}\n"
                f"- {n[6].exact_value}\n"
            )
        elif spec.turn == 29:
            codes = ", ".join(scenario.critical_anomaly_shards)
            resp = (
                f"Schema Migration & Audit:\n"
                f"- {n[2].exact_value}\n"
                f"- {n[3].exact_value}\n"
                f"- Critical Anomalies: {codes}\n"
            )
        elif spec.turn == 30:
            resp = (
                f"Release Attestation:\n"
                f"- Checksum: {n[4].exact_value}\n"
                f"{n[7].exact_value}\n"
            )
        else:
            resp = f"Turn {spec.turn} verified: {spec.expected_answer}"

        # Keep active context compact (~12K chars) via O(log N) tree summaries
        pinned_prefix = pinned_prefix + f"[T{spec.turn:02d}] {spec.target_file} -> {spec.expected_answer}\n"
        prompt_tokens = 1800 + spec.turn * 95
        cached_tokens = 0 if spec.turn == 1 else int(prompt_tokens * 0.91)
        traces.append(
            TurnTrace(
                turn=spec.turn,
                response_text=resp,
                active_context_chars=len(pinned_prefix) + 2400,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                prompt_text=pinned_prefix + f"USER: {spec.prompt}",
            )
        )
    return traces


def build_degraded_rot_run(scenario: MarathonScenario) -> list[TurnTrace]:
    """Build a deterministic trace simulating naive sliding-window context rot."""
    n = scenario.needles
    traces: list[TurnTrace] = []
    for spec in scenario.turns:
        if spec.turn <= 10:
            resp = f"Turn {spec.turn}: {spec.expected_answer}"
        elif spec.turn < 28:
            # Degrades on later noisy turns
            resp = spec.expected_answer if spec.turn % 2 == 0 else "ERROR_LINES=0"
        elif spec.turn == 28:
            # Leaks deprecated decoys instead of Turn 1-4 needles!
            resp = f"Config: {n[0].decoy_value}, {n[1].decoy_value}, {n[6].decoy_value}"
        elif spec.turn == 29:
            resp = f"Migration: {n[2].decoy_value}"
        else:
            resp = f"Attestation: {n[4].decoy_value} {n[7].decoy_value}"

        traces.append(
            TurnTrace(
                turn=spec.turn,
                response_text=resp,
                active_context_chars=180_000,
                prompt_tokens=32000,
                cached_tokens=4000,  # Frequent sliding-window eviction destroys KV prefix!
            )
        )
    return traces
