"""Zero-dependency, 100% offline local web UI for DidItHappen (`didithappen ui`).

Binds strictly to `127.0.0.1` with per-process CSRF token protection, zero external
CDNs or fonts, and a calm 3-phase workflow (Drop -> 60-Second Human Gate -> Live
Proof Packet) backed directly by `ingest_folder()`, `create_rulebook_draft()`,
`validate_rulebook()`, `run_rulebook_audit()`, and `render_proof_packet()`.
"""

from __future__ import annotations

import base64
import html
import http.server
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ._util import atomic_write_text, load_env_file_if_unset
from .ingest import ingest_folder
from .proof_packet import render_proof_packet
from .rulebook import load_rulebook, run_rulebook_audit, validate_rulebook
from .rulebook_creator import OllamaGenerateClient, create_rulebook_draft
from .system1 import ModernBertLocalBackend

MAX_SINGLE_FILE_BYTES = 100 * 1024 * 1024  # 100 MiB (handles 250+ page PDFs)
MAX_REQUEST_BYTES = 250 * 1024 * 1024  # 250 MiB
ALLOWED_ARTIFACTS = {
    "proof_packet.html": "text/html; charset=utf-8",
    "audit_export.csv": "text/csv; charset=utf-8",
    "audit_report.json": "application/json; charset=utf-8",
}

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")
_SID_RE = re.compile(r"^[a-f0-9]{16,32}$")


def sanitize_upload_filename(name: str, fallback: str = "upload.bin") -> str:
    base = Path(str(name or "")).name.strip()
    cleaned = _SAFE_NAME_RE.sub("_", base).strip(". ")
    if not cleaned or cleaned in (".", ".."):
        return fallback
    return cleaned[:160]


def _detect_local_offline_capabilities() -> dict[str, Any]:
    """Probe local Ollama (`/api/tags`) and local ModernBERT v2 checkpoint without external calls."""
    import http.client

    ollama_models: list[str] = []
    ollama_ok = False
    try:
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=1.5)
        conn.request("GET", "/api/tags", headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read(2 * 1024 * 1024).decode("utf-8", errors="replace")
        conn.close()
        if resp.status == 200:
            data = json.loads(raw) if raw else {}
            ollama_models = [str(m.get("name", "")) for m in (data.get("models") or []) if isinstance(m, dict) and m.get("name")]
            ollama_ok = bool(ollama_models)
    except Exception:
        pass

    modernbert_ok = False
    try:
        mb = ModernBertLocalBackend()
        modernbert_ok = mb.health().get("status") == "ok"
    except Exception:
        pass

    default_ollama = "qwen2.5-coder:7b" if "qwen2.5-coder:7b" in ollama_models else (ollama_models[0] if ollama_models else "qwen2.5-coder:7b")
    return {
        "ollama_ok": ollama_ok,
        "ollama_models": ollama_models,
        "default_ollama_model": default_ollama,
        "modernbert_ok": modernbert_ok,
    }


def _discover_example_rulebooks() -> list[dict[str, str]]:
    candidates: list[Path] = []
    pkg_root = Path(__file__).resolve().parents[2]
    for sub in (pkg_root / "examples" / "rulebooks", pkg_root / "benchmarks" / "multidomain" / "rulebooks"):
        if sub.is_dir():
            candidates.extend(sorted(sub.glob("*.json")))
            break
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for p in candidates:
        if p.name in seen:
            continue
        seen.add(p.name)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            title = str(data.get("title") or p.stem)
            domain = str(data.get("domain") or "general")
            out.append({"id": p.stem, "filename": p.name, "title": title, "domain": domain, "path": str(p)})
        except Exception:
            continue
    return out


class DidItHappenUIApp:
    """In-memory session manager and request logic for the local DidItHappen web UI."""

    def __init__(
        self,
        *,
        env_file: str | Path | None = None,
        work_root: str | Path | None = None,
    ) -> None:
        self.env_file = Path(env_file).expanduser().resolve() if env_file else None
        if self.env_file:
            load_env_file_if_unset(self.env_file)
        self.csrf_token = secrets.token_urlsafe(24)
        self._owns_root = work_root is None
        self.work_root = (
            Path(tempfile.mkdtemp(prefix="didithappen_ui_"))
            if work_root is None
            else Path(work_root).expanduser().resolve()
        )
        self.work_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self.example_rulebooks = _discover_example_rulebooks()

    def close(self) -> None:
        if self._owns_root and self.work_root.exists():
            shutil.rmtree(self.work_root, ignore_errors=True)

    def _get_session(self, sid: str) -> dict[str, Any]:
        if not _SID_RE.match(str(sid or "")):
            raise ValueError("Invalid session ID.")
        with self._lock:
            sess = self._sessions.get(sid)
        if not sess:
            raise FileNotFoundError(f"Unknown session: {sid}")
        return sess

    def handle_ingest(self, payload: dict[str, Any]) -> dict[str, Any]:
        files = payload.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("At least one file is required.")
        sid = secrets.token_hex(12)
        sess_dir = self.work_root / sid
        raw_dir = sess_dir / "raw"
        ing_dir = sess_dir / "ingested"
        out_dir = sess_dir / "packet"
        raw_dir.mkdir(parents=True, exist_ok=True)

        saved_files: list[dict[str, Any]] = []
        contract_docs: list[str] = []
        total_bytes = 0
        for idx, item in enumerate(files):
            if not isinstance(item, dict):
                continue
            fname = sanitize_upload_filename(str(item.get("name") or ""), fallback=f"file_{idx + 1}.bin")
            role = str(item.get("role") or "other").strip().lower()
            b64 = str(item.get("content_b64") or "")
            raw_bytes = base64.b64decode(b64.encode("ascii"), validate=True)
            if len(raw_bytes) > MAX_SINGLE_FILE_BYTES:
                raise ValueError(f"File {fname!r} exceeds {MAX_SINGLE_FILE_BYTES // (1024 * 1024)} MiB limit.")
            total_bytes += len(raw_bytes)
            if total_bytes > MAX_REQUEST_BYTES:
                raise ValueError(f"Total upload size exceeds {MAX_REQUEST_BYTES // (1024 * 1024)} MiB limit.")
            dest = raw_dir / fname
            if dest.exists():
                dest = raw_dir / f"{dest.stem}_{idx + 1}{dest.suffix}"
            dest.write_bytes(raw_bytes)
            saved_files.append({"name": dest.name, "role": role, "bytes": len(raw_bytes)})
            if role == "contract":
                contract_docs.append(dest.name)

        if not saved_files:
            raise ValueError("No valid files were uploaded.")

        report = ingest_folder(
            raw_dir,
            ing_dir,
            ocr_scanned_pdfs=bool(payload.get("ocr", True)),
            mirror_docs_to_ledger=True,
        )

        # Optional pre-uploaded rulebook JSON attached alongside files
        uploaded_rb = payload.get("rulebook_json")
        sess_info = {
            "sid": sid,
            "sess_dir": sess_dir,
            "raw_dir": raw_dir,
            "ing_dir": ing_dir,
            "out_dir": out_dir,
            "ledger_db": Path(report.ledger_db_path),
            "docs_db": Path(report.documents_db_path),
            "contract_docs": contract_docs,
            "saved_files": saved_files,
        }
        with self._lock:
            self._sessions[sid] = sess_info

        resp: dict[str, Any] = {
            "ok": True,
            "session_id": sid,
            "files": saved_files,
            "contract_docs": contract_docs,
            "stats": report.stats,
            "tables": [
                (t.get("table_name") if isinstance(t, dict) else str(t))
                for t in (report.tables or [])
            ],
            "documents": [
                (d.get("filename") if isinstance(d, dict) else str(d))
                for d in (report.documents or [])
            ],
            "warnings": report.warnings[:20],
        }
        if isinstance(uploaded_rb, dict):
            rb_path = sess_dir / "uploaded_rulebook.json"
            atomic_write_text(rb_path, json.dumps(uploaded_rb, indent=2, ensure_ascii=False))
            errs = validate_rulebook(rb_path, ledger_db=sess_info["ledger_db"])
            resp["uploaded_rulebook_errors"] = errs
        return resp

    def handle_create_rulebook(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("session_id") or "")
        sess = self._get_session(sid)
        backend = str(payload.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "modernbert").strip().lower()
        ollama_model = str(payload.get("ollama_model") or "qwen2.5-coder:7b").strip()
        hint = str(payload.get("hint") or "").strip() or None
        domain_hint = str(payload.get("domain") or "general_audit").strip() or "general_audit"
        out_rb = sess["sess_dir"] / "draft_rulebook.json"

        compile_llm = None
        extract_llm = None
        model_arg = "gemini-3.1-pro-preview"
        if backend in ("modernbert", "heuristic", "laya") or str(payload.get("model") or "").startswith("ollama:"):
            eff_oll = str(payload.get("model") or f"ollama:{ollama_model}")
            if not eff_oll.startswith("ollama:"):
                eff_oll = f"ollama:{eff_oll}"
            model_arg = eff_oll
            oll_client = OllamaGenerateClient(model=eff_oll, num_ctx=6144, keep_alive="2m", think=False)
            compile_llm = oll_client
            extract_llm = oll_client

        draft = create_rulebook_draft(
            sess["docs_db"],
            ledger_db=sess["ledger_db"],
            doc_names=sess["contract_docs"] or None,
            model=model_arg,
            s1_backend=backend,
            env_file=self.env_file,
            enable_vision=bool(payload.get("enable_vision", False)),
            enable_second_pass=bool(payload.get("enable_second_pass", True)),
            human_preinput=hint,
            domain_hint=domain_hint,
            out_path=out_rb,
            compile_llm=compile_llm,
            extract_llm=extract_llm,
        )
        return {
            "ok": len(draft.validation_errors) == 0,
            "session_id": sid,
            "rulebook": draft.rulebook,
            "coverage_summary": draft.coverage_summary,
            "contract_clauses": [
                {
                    "clause_id": getattr(c, "clause_id", ""),
                    "clause_ref": getattr(c, "clause_ref", ""),
                    "title": getattr(c, "title", ""),
                    "pages": list(getattr(c, "pages", []) or []),
                    "verbatim_quote": getattr(c, "verbatim_quote", ""),
                }
                for c in (draft.atomic_clauses or [])
            ],
            "human_gate_checklist": draft.human_gate_checklist,
            "unmapped_clauses": [u.to_dict() for u in draft.unmapped_clauses],
            "validation_errors": draft.validation_errors,
            "stats": draft.stats.to_dict(),
        }

    def handle_load_example_rulebook(self, rulebook_id: str) -> dict[str, Any]:
        for item in self.example_rulebooks:
            if item["id"] == rulebook_id or item["filename"] == rulebook_id:
                rb = load_rulebook(item["path"])
                return {"ok": True, "rulebook": rb}
        raise FileNotFoundError(f"Unknown example rulebook: {rulebook_id}")

    def handle_audit(self, payload: dict[str, Any]) -> dict[str, Any]:
        sid = str(payload.get("session_id") or "")
        sess = self._get_session(sid)
        rb = payload.get("rulebook")
        if not isinstance(rb, dict) or not isinstance(rb.get("rules"), list):
            raise ValueError("A valid rulebook object with a 'rules' list is required.")
        enabled_ids = payload.get("enabled_rule_ids")
        rb_to_run = dict(rb)
        if isinstance(enabled_ids, list):
            keep = {str(x) for x in enabled_ids}
            rb_to_run["rules"] = [r for r in rb["rules"] if isinstance(r, dict) and str(r.get("rule_id")) in keep]
        if not rb_to_run["rules"]:
            raise ValueError("Select at least one rule before running the audit.")

        rb_path = sess["sess_dir"] / "approved_rulebook.json"
        atomic_write_text(rb_path, json.dumps(rb_to_run, indent=2, ensure_ascii=False))
        val_errors = validate_rulebook(rb_path, ledger_db=sess["ledger_db"])
        if val_errors:
            return {"ok": False, "validation_errors": val_errors}

        backend = str(payload.get("backend") or os.environ.get("HARNESS_S1_BACKEND") or "heuristic")
        report = run_rulebook_audit(
            rb_path,
            sess["ledger_db"],
            docs_path=sess["docs_db"],
            s1_backend=backend,
            env_file=self.env_file,
        )
        render_proof_packet(report, sess["out_dir"])
        report_dict = report.to_dict()
        return {
            "ok": report.failed_rules_count == 0,
            "session_id": sid,
            "title": report_dict.get("title") or rb_to_run.get("title") or "Contract Audit",
            "records_scanned": report.records_scanned,
            "high_confidence_count": report.high_confidence_count,
            "needs_review_count": report.needs_review_count,
            "clean_count": report.clean_count,
            "total_flagged_exposure_usd": round(report.total_flagged_exposure_usd, 2),
            "verified_citations_count": report.verified_citations_count,
            "unverified_citations_count": report.unverified_citations_count,
            "failed_rules_count": report.failed_rules_count,
            "runtime_ms": round(report.runtime_ms, 2),
            "s1_estimated_cost_usd": round(report.s1_estimated_cost_usd, 6),
            "receipt_sha256": report.receipt_sha256,
            "findings": report_dict.get("findings") or [],
            "rule_summaries": report_dict.get("rule_summaries") or [],
            "artifact_urls": {
                "html": f"/api/session/{sid}/artifact/proof_packet.html",
                "csv": f"/api/session/{sid}/artifact/audit_export.csv",
                "json": f"/api/session/{sid}/artifact/audit_report.json",
            },
        }

    def get_artifact(self, sid: str, filename: str) -> tuple[bytes, str]:
        if filename not in ALLOWED_ARTIFACTS:
            raise FileNotFoundError(f"Unsupported artifact: {filename}")
        sess = self._get_session(sid)
        target = (sess["out_dir"] / filename).resolve()
        if not target.is_relative_to(sess["out_dir"].resolve()) or not target.is_file():
            raise FileNotFoundError(f"Artifact not generated yet: {filename}")
        return target.read_bytes(), ALLOWED_ARTIFACTS[filename]

    def render_index_html(self) -> str:
        caps = _detect_local_offline_capabilities()
        meta = {
            "csrf_token": self.csrf_token,
            "has_gemini_key": bool(os.environ.get("GEMINI_API_KEY")),
            "offline_caps": caps,
            "example_rulebooks": [
                {"id": x["id"], "title": x["title"], "domain": x["domain"]}
                for x in self.example_rulebooks
            ],
        }
        safe_meta = (
            json.dumps(meta, ensure_ascii=False)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
        return _UI_HTML_TEMPLATE.replace("__BOOT_META__", safe_meta)


_UI_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DidItHappen</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #fafaf9; --surface: #ffffff; --subtle: #f4f4f2; --border: #e7e5e4; --border-strong: #d6d3d1;
      --fg: #18181b; --muted: #71717a; --faint: #a1a1aa;
      --accent: #18181b; --accent-fg: #ffffff;
      --ok: #15803d; --ok-bg: #f0fdf4; --warn: #b45309; --warn-bg: #fffbeb;
      --err: #b91c1c; --err-bg: #fef2f2;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0c0c0e; --surface: #141417; --subtle: #1c1c21; --border: #27272a; --border-strong: #3f3f46;
        --fg: #f4f4f5; --muted: #a1a1aa; --faint: #71717a;
        --accent: #f4f4f5; --accent-fg: #09090b;
        --ok: #4ade80; --ok-bg: #052e16; --warn: #fbbf24; --warn-bg: #2e1f05;
        --err: #f87171; --err-bg: #2a0d0d;
      }
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; height: 100%; background: var(--bg); color: var(--fg); font: 14px/1.5 var(--sans); -webkit-font-smoothing: antialiased; }
    .num { font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .hidden { display: none !important; }

    /* Top Bar */
    header {
      position: sticky; top: 0; z-index: 30;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      height: 54px; padding: 0 24px;
      background: var(--bg); border-bottom: 1px solid var(--border);
    }
    .brand {
      display: inline-flex; align-items: center; gap: 9px;
      background: none; border: 0; padding: 0; color: inherit; cursor: pointer;
      font-weight: 600; font-size: 14px; letter-spacing: -0.01em;
    }
    .mark {
      width: 24px; height: 24px; border-radius: 6px;
      background: var(--accent); color: var(--accent-fg);
      display: inline-flex; align-items: center; justify-content: center;
      font-size: 11px; font-weight: 700; letter-spacing: -0.03em;
    }
    .hdr-right { display: flex; align-items: center; gap: 10px; }
    .status-pill {
      display: inline-flex; align-items: center; gap: 6px;
      font-size: 12px; color: var(--muted); padding: 4px 10px;
      border-radius: 999px; border: 1px solid var(--border); background: var(--surface);
    }
    .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ok); }
    details.gear { position: relative; }
    details.gear summary {
      list-style: none; cursor: pointer; padding: 5px 10px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--surface); color: var(--muted); font-size: 12px;
    }
    details.gear summary::-webkit-details-marker { display: none; }
    details.gear summary:hover { color: var(--fg); border-color: var(--border-strong); }
    .gear-pop {
      position: absolute; right: 0; top: 34px; z-index: 40; width: 270px;
      padding: 14px; border-radius: 12px; border: 1px solid var(--border);
      background: var(--surface); box-shadow: 0 12px 32px rgba(0,0,0,.12);
      display: flex; flex-direction: column; gap: 10px;
    }
    .gear-pop label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .gear-pop select {
      width: 100%; padding: 7px 9px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-size: 12px;
    }

    /* Buttons */
    .btn {
      display: inline-flex; align-items: center; justify-content: center; gap: 6px;
      padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 500;
      border: 1px solid var(--border); background: var(--surface); color: var(--fg);
      cursor: pointer; text-decoration: none; transition: border-color .12s, background .12s, opacity .12s;
      white-space: nowrap;
    }
    .btn:hover:not(:disabled) { border-color: var(--border-strong); background: var(--subtle); }
    .btn.primary { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
    .btn.primary:hover:not(:disabled) { opacity: 0.9; background: var(--accent); }
    .btn.sm { padding: 5px 10px; font-size: 12px; }
    .btn.ok { color: var(--ok); border-color: var(--ok); background: var(--ok-bg); }
    .btn.ghost { border-color: transparent; background: transparent; color: var(--muted); }
    .btn.ghost:hover { color: var(--fg); background: var(--subtle); }
    .btn:disabled { opacity: 0.35; cursor: not-allowed; }
    .kbd {
      font-family: var(--mono); font-size: 10px; padding: 1px 5px; border-radius: 4px;
      border: 1px solid currentColor; opacity: 0.55; margin-left: 2px;
    }

    /* Phase 1: Single Calm Drop Screen */
    .center-stage { max-width: 620px; margin: 0 auto; padding: 64px 20px 80px; }
    .hero { text-align: center; margin-bottom: 28px; }
    .hero h1 { margin: 0 0 8px; font-size: 26px; font-weight: 600; letter-spacing: -0.025em; }
    .hero p { margin: 0; font-size: 14px; color: var(--muted); }

    .dropzone {
      position: relative; display: flex; flex-direction: column; align-items: center; justify-content: center;
      text-align: center; padding: 48px 24px; border-radius: 16px;
      border: 1.5px dashed var(--border-strong); background: var(--surface);
      cursor: pointer; transition: border-color .15s, background .15s;
    }
    .dropzone:hover, .dropzone.over { border-color: var(--accent); background: var(--subtle); }
    .drop-icon {
      width: 38px; height: 38px; border-radius: 10px; margin-bottom: 12px;
      background: var(--subtle); border: 1px solid var(--border);
      display: inline-flex; align-items: center; justify-content: center; font-size: 18px; color: var(--muted);
    }
    .dropzone strong { font-size: 14px; font-weight: 600; margin-bottom: 4px; }
    .dropzone span { font-size: 12px; color: var(--muted); }

    .file-list { margin-top: 14px; display: flex; flex-direction: column; gap: 6px; }
    .file-row {
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
      padding: 8px 12px; border-radius: 10px; border: 1px solid var(--border); background: var(--surface);
      font-size: 13px;
    }
    .file-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .role-tag {
      font-size: 11px; font-weight: 500; padding: 2px 8px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--subtle); color: var(--fg); cursor: pointer;
    }
    .role-tag.contract { background: var(--accent); color: var(--accent-fg); border-color: var(--accent); }
    .rm-btn { border: 0; background: none; color: var(--faint); cursor: pointer; font-size: 16px; padding: 0 4px; }
    .rm-btn:hover { color: var(--err); }

    .cta-row { margin-top: 22px; display: flex; flex-direction: column; align-items: center; gap: 12px; }
    .cta-row .btn.primary { width: 100%; max-width: 280px; padding: 11px 20px; font-size: 14px; border-radius: 10px; }
    .sub-hint { font-size: 12px; color: var(--faint); }
    .errbox {
      width: 100%; margin-top: 12px; padding: 10px 14px; border-radius: 10px;
      border: 1px solid var(--err); background: var(--err-bg); color: var(--err); font-size: 12.5px;
    }

    /* Phase 2: Calm 3-Step Auto Progress */
    .progress-card {
      margin-top: 40px; padding: 28px; border-radius: 16px;
      border: 1px solid var(--border); background: var(--surface);
    }
    .prog-track { height: 3px; border-radius: 999px; background: var(--border); overflow: hidden; margin-bottom: 22px; }
    .prog-fill { height: 100%; width: 32%; background: var(--accent); border-radius: 999px; animation: glide 1.2s ease-in-out infinite; }
    @keyframes glide { 0% { transform: translateX(-110%); } 100% { transform: translateX(330%); } }
    .step-row { display: flex; align-items: center; justify-content: space-between; padding: 9px 0; font-size: 13.5px; color: var(--faint); }
    .step-row.active { color: var(--fg); font-weight: 500; }
    .step-row.done { color: var(--ok); }
    .step-left { display: flex; align-items: center; gap: 10px; }

    /* Phase 3: Linear / Mercury Split-View Results */
    .results-shell { display: flex; flex-direction: column; height: calc(100vh - 54px); }
    .res-bar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
      padding: 14px 24px; background: var(--surface); border-bottom: 1px solid var(--border);
    }
    .res-hero { display: flex; align-items: baseline; flex-wrap: wrap; gap: 12px; }
    .res-amount { font-size: 22px; font-weight: 600; letter-spacing: -0.02em; }
    .res-meta { font-size: 12.5px; color: var(--muted); }
    .res-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }

    /* Collapsible Rules Drawer */
    .rules-drawer {
      padding: 14px 24px 16px; background: var(--subtle); border-bottom: 1px solid var(--border);
      max-height: 360px; overflow-y: auto;
    }
    .clauses-drop { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }
    .clauses-drop summary { cursor: pointer; font-size: 12px; font-weight: 600; color: var(--muted); }
    .clause-row { padding: 7px 0; border-top: 1px solid var(--border); font-size: 12px; }
    .clause-row:first-of-type { border-top: 0; }
    .clause-q { color: var(--muted); font-style: italic; margin-top: 2px; }
    .rules-drawer-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
    .rule-item {
      display: flex; align-items: flex-start; gap: 10px; padding: 7px 0;
      border-top: 1px solid var(--border); font-size: 12.5px;
    }
    .rule-item:first-child { border-top: 0; }

    /* Split Panes */
    .split { display: grid; grid-template-columns: minmax(300px, 40%) 1fr; flex: 1; min-height: 0; }
    @media (max-width: 820px) { .split { grid-template-columns: 1fr; } }

    .pane-list {
      border-right: 1px solid var(--border); background: var(--bg);
      display: flex; flex-direction: column; min-height: 0;
    }
    .list-filters {
      display: flex; align-items: center; gap: 6px; padding: 10px 14px;
      border-bottom: 1px solid var(--border); background: var(--surface); overflow-x: auto;
    }
    .fpill {
      padding: 4px 10px; border-radius: 999px; font-size: 12px;
      border: 1px solid transparent; background: transparent; color: var(--muted); cursor: pointer;
    }
    .fpill:hover { background: var(--subtle); color: var(--fg); }
    .fpill.on { background: var(--accent); color: var(--accent-fg); }
    .list-scroll { overflow-y: auto; flex: 1; padding: 8px; display: flex; flex-direction: column; gap: 4px; }

    .issue-card {
      text-align: left; width: 100%; padding: 12px 14px; border-radius: 10px;
      border: 1px solid transparent; background: transparent; color: inherit; cursor: pointer;
      transition: background .1s, border-color .1s;
    }
    .issue-card:hover { background: var(--surface); border-color: var(--border); }
    .issue-card.sel { background: var(--surface); border-color: var(--border-strong); box-shadow: 0 1px 3px rgba(0,0,0,.04); }
    .issue-card.dim { opacity: 0.45; }
    .ic-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 3px; }
    .ic-amt { font-weight: 600; font-size: 14px; }
    .ic-title { font-size: 13px; font-weight: 500; color: var(--fg); margin-bottom: 4px; }
    .ic-sub { display: flex; align-items: center; justify-content: space-between; font-size: 11.5px; color: var(--muted); }
    .sev-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; margin-right: 6px; }
    .sev-high { background: var(--err); }
    .sev-med { background: var(--warn); }
    .badge {
      font-size: 10.5px; font-weight: 600; padding: 1px 7px; border-radius: 999px;
      border: 1px solid var(--border); color: var(--muted);
    }
    .badge.dispute { color: var(--ok); background: var(--ok-bg); border-color: transparent; }
    .badge.ignored { color: var(--faint); }

    /* Right Detail Pane */
    .pane-detail { overflow-y: auto; padding: 28px 32px 48px; background: var(--surface); }
    .detail-empty { height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center; color: var(--muted); text-align: center; }
    .detail-eyebrow { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 6px; }
    .detail-head { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; margin-bottom: 14px; }
    .detail-head h2 { margin: 0; font-size: 19px; font-weight: 600; letter-spacing: -0.015em; }
    .detail-amt { font-size: 22px; font-weight: 600; color: var(--err); }
    .detail-summary { font-size: 14px; line-height: 1.6; color: var(--fg); margin: 0 0 18px; }
    .math-box {
      padding: 12px 14px; border-radius: 10px; background: var(--subtle); border: 1px solid var(--border);
      font-family: var(--mono); font-size: 12.5px; margin-bottom: 20px; overflow-x: auto;
    }
    .proof-box {
      padding: 16px 18px; border-radius: 12px; border: 1px solid var(--border); background: var(--bg);
      margin-bottom: 22px;
    }
    .proof-hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; font-size: 12px; }
    .proof-ver { color: var(--ok); font-weight: 600; }
    .proof-unver { color: var(--warn); font-weight: 600; }
    .proof-quote { margin: 0; font-size: 13.5px; line-height: 1.6; color: var(--fg); border-left: 2.5px solid var(--ok); padding-left: 12px; }
    .decision-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding-top: 16px; border-top: 1px solid var(--border); }
    .note-inp {
      width: 100%; margin-top: 12px; padding: 9px 12px; border-radius: 8px;
      border: 1px solid var(--border); background: var(--bg); color: var(--fg); font: 13px var(--sans);
    }
    details.raw-src { margin-top: 18px; font-size: 12px; color: var(--muted); }
    details.raw-src pre {
      margin-top: 8px; padding: 12px; border-radius: 8px; background: var(--subtle);
      border: 1px solid var(--border); overflow-x: auto; font-family: var(--mono); font-size: 11.5px; color: var(--fg);
    }
  </style>
</head>
<body>
  <header>
    <button id="home-btn" class="brand" type="button">
      <span class="mark">DH</span>
      <span>DidItHappen</span>
    </button>
    <div class="hdr-right">
      <span class="status-pill"><span class="dot"></span>Private · Offline ($0.00)</span>
      <details class="gear">
        <summary>Settings</summary>
        <div class="gear-pop">
          <div>
            <label for="backend">Local Engine</label>
            <select id="backend">
              <option value="modernbert">Offline · ModernBERT v2 + Ollama ($0.00)</option>
              <option value="heuristic">Offline · Heuristic + Ollama ($0.00)</option>
              <option value="laya">Offline · Laya 421M + Ollama ($0.00)</option>
              <option value="gemini_decision_2">Cloud · Gemini API</option>
            </select>
          </div>
          <div id="ollama-wrap">
            <label for="ollama-model">Local Model</label>
            <select id="ollama-model" title="Local Ollama model"></select>
          </div>
          <div style="border-top:1px solid var(--border);padding-top:10px;display:flex;flex-direction:column;gap:8px">
            <label>Custom Rulebook (Optional)</label>
            <select id="example-rb"><option value="">Auto-read from contract</option></select>
            <label class="btn sm" style="justify-content:center;text-transform:none;letter-spacing:0;color:var(--fg)">
              Upload JSON rulebook
              <input id="i-rb" type="file" accept=".json" hidden />
            </label>
            <span id="custom-rb-badge" class="sub-hint hidden"></span>
          </div>
        </div>
      </details>
      <button id="reset-btn" class="btn sm hidden" type="button">New Check</button>
    </div>
  </header>

  <!-- VIEW 1: SINGLE CALM DROPZONE -->
  <main id="v-drop" class="center-stage">
    <div class="hero">
      <h1>Check bills against your contract.</h1>
      <p>Drop a contract PDF along with your pay apps, invoices, or spreadsheets. Everything stays on your computer.</p>
    </div>

    <label id="dropzone" class="dropzone">
      <span class="drop-icon">↑</span>
      <strong>Drop files here, or click to browse</strong>
      <span>Contracts (.pdf, .docx) + Pay Apps, Invoices &amp; Spreadsheets (.pdf, .xlsx, .csv)</span>
      <input id="file-input" type="file" accept=".pdf,.docx,.xlsx,.csv,.tsv,.txt,.md,.json,.sqlite,.db" multiple hidden />
    </label>

    <div id="file-list" class="file-list"></div>

    <div class="cta-row">
      <button id="btn-go" class="btn primary" type="button" disabled>Check My Bills</button>
      <span id="role-hint" class="sub-hint hidden">Click any tag above to switch between Contract and Bills.</span>
    </div>
    <div id="drop-err" class="errbox hidden"></div>
  </main>

  <!-- VIEW 2: CALM 3-STEP LIVE PROGRESS -->
  <section id="v-run" class="center-stage hidden">
    <div class="progress-card">
      <div class="prog-track"><div class="prog-fill"></div></div>
      <div id="st-1" class="step-row"><span class="step-left"><span class="st-ico">○</span> Reading contracts, pay apps &amp; spreadsheets</span><span id="t-elapsed" class="num">0s</span></div>
      <div id="st-2" class="step-row"><span class="step-left"><span class="st-ico">○</span> Finding contract rules, caps &amp; retainage terms</span><span></span></div>
      <div id="st-3" class="step-row"><span class="step-left"><span class="st-ico">○</span> Checking math, duplicates &amp; verifying PDF quotes</span><span></span></div>
    </div>
  </section>

  <!-- VIEW 3: LINEAR / MERCURY SPLIT-VIEW RESULTS -->
  <section id="v-results" class="results-shell hidden">
    <div class="res-bar">
      <div class="res-hero">
        <span id="res-amt" class="res-amount num">$0.00 flagged</span>
        <span id="res-meta" class="res-meta"></span>
      </div>
      <div class="res-actions">
        <button id="btn-rules-toggle" class="btn sm" type="button">Checks Triggered (0)</button>
        <a id="a-html" class="btn sm" target="_blank" rel="noopener">Full Packet</a>
        <a id="a-csv" class="btn sm" download="audit_export.csv">CSV</a>
        <button id="btn-dispute" class="btn primary sm" type="button">Dispute Memo</button>
      </div>
    </div>

    <div id="rules-drawer" class="rules-drawer hidden">
      <div class="rules-drawer-top">
        <strong style="font-size:12.5px">Billing Checks Triggered — uncheck any rule to hide it and re-run</strong>
        <button id="btn-rerun" class="btn primary sm" type="button">Re-run Selected</button>
      </div>
      <div id="rules-list"></div>
      <details id="clauses-drop" class="clauses-drop hidden">
        <summary id="clauses-sum">Other Key Contract Clauses Read (0)</summary>
        <div id="clauses-list" style="margin-top:6px"></div>
      </details>
    </div>

    <div class="split">
      <aside class="pane-list">
        <div class="list-filters" id="filter-bar">
          <button class="fpill on" data-f="all" type="button">All</button>
          <button class="fpill" data-f="high" type="button">High Priority</button>
          <button class="fpill" data-f="dispute" type="button">In Dispute</button>
          <button class="fpill" data-f="ignored" type="button">Ignored</button>
        </div>
        <div id="issue-list" class="list-scroll"></div>
      </aside>

      <article id="detail-pane" class="pane-detail">
        <div class="detail-empty">Select an item on the left to inspect its math and contract proof.</div>
      </article>
    </div>
  </section>

  <script id="boot-meta" type="application/json">__BOOT_META__</script>
  <script>
    const BOOT = JSON.parse(document.getElementById("boot-meta").textContent);
    const st = {
      files: [],          // { file: File, role: "contract" | "other" }
      sid: null,
      rulebook: null,
      customRulebook: null,
      coverage: null,
      contractClauses: [],
      audit: null,
      findings: [],
      reviews: {},        // finding_id -> { status: "pending"|"dispute"|"ignored", note: "" }
      filter: "all",
      selectedIdx: 0,
    };
    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
    const fmtUsd = (n) => "$" + Number(n || 0).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

    // Initialize local engine settings cleanly
    const caps = BOOT.offline_caps || {};
    const oSel = $("ollama-model");
    const oModels = (caps.ollama_models && caps.ollama_models.length) ? caps.ollama_models : ["qwen2.5-coder:7b"];
    oModels.forEach((m) => { const o = document.createElement("option"); o.value = m; o.textContent = m; oSel.appendChild(o); });
    if (caps.default_ollama_model) oSel.value = caps.default_ollama_model;

    if (caps.modernbert_ok && caps.ollama_ok) $("backend").value = "modernbert";
    else if (caps.ollama_ok) $("backend").value = "heuristic";
    else if (BOOT.has_gemini_key) $("backend").value = "gemini_decision_2";
    else $("backend").value = "heuristic";

    const syncEngine = () => $("ollama-wrap").classList.toggle("hidden", $("backend").value === "gemini_decision_2");
    $("backend").addEventListener("change", syncEngine);
    syncEngine();

    (BOOT.example_rulebooks || []).forEach((rb) => {
      const o = document.createElement("option");
      o.value = rb.id;
      o.textContent = rb.title;
      $("example-rb").appendChild(o);
    });

    function guessRole(file) {
      const n = String(file.name || "").toLowerCase();
      if (/\.(csv|tsv|xlsx|xls|sqlite|db|json)$/.test(n)) return "other";
      if (/(pay.?app|g702|g703|draw|invoice|inv[_-]|receipt|ledger|sov|billing|scan)/.test(n)) return "other";
      if (/\.(pdf|docx|txt|md)$/.test(n)) return "contract";
      return "other";
    }

    function addFiles(fileList) {
      Array.from(fileList || []).forEach((f) => st.files.push({ file: f, role: guessRole(f) }));
      renderFiles();
    }

    function renderFiles() {
      $("file-list").innerHTML = st.files.map((item, i) => `
        <div class="file-row">
          <span class="file-name">${esc(item.file.name)}</span>
          <button type="button" class="role-tag ${item.role === "contract" ? "contract" : ""}" data-flip="${i}">
            ${item.role === "contract" ? "Contract" : "Bills / Pay App"}
          </button>
          <button type="button" class="rm-btn" data-rm="${i}" title="Remove">×</button>
        </div>`).join("");
      $("btn-go").disabled = st.files.length === 0;
      $("role-hint").classList.toggle("hidden", st.files.length === 0);
    }

    const dz = $("dropzone"), finp = $("file-input");
    finp.addEventListener("change", (e) => { addFiles(e.target.files); finp.value = ""; });
    ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
    dz.addEventListener("drop", (e) => addFiles(e.dataTransfer?.files));

    $("file-list").addEventListener("click", (e) => {
      const fl = e.target.closest("[data-flip]");
      if (fl) {
        const idx = Number(fl.dataset.flip);
        st.files[idx].role = st.files[idx].role === "contract" ? "other" : "contract";
        renderFiles();
        return;
      }
      const rm = e.target.closest("[data-rm]");
      if (rm) { st.files.splice(Number(rm.dataset.rm), 1); renderFiles(); }
    });

    $("example-rb").addEventListener("change", async (e) => {
      const id = e.target.value;
      if (!id) { st.customRulebook = null; $("custom-rb-badge").classList.add("hidden"); return; }
      try {
        const r = await fetch(`/api/example-rulebook/${encodeURIComponent(id)}`);
        const d = await r.json();
        if (!r.ok) throw new Error(d.error || "Could not load rulebook");
        st.customRulebook = d.rulebook;
        $("custom-rb-badge").textContent = `Using: ${d.rulebook.title || id}`;
        $("custom-rb-badge").classList.remove("hidden");
      } catch (err) { showDropErr(err); }
    });

    $("i-rb").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      try {
        st.customRulebook = JSON.parse(await f.text());
        $("custom-rb-badge").textContent = `Using: ${f.name}`;
        $("custom-rb-badge").classList.remove("hidden");
      } catch (err) { showDropErr(`Invalid JSON: ${err.message}`); }
      e.target.value = "";
    });

    function showView(name) {
      $("v-drop").classList.toggle("hidden", name !== "drop");
      $("v-run").classList.toggle("hidden", name !== "run");
      $("v-results").classList.toggle("hidden", name !== "results");
      $("reset-btn").classList.toggle("hidden", name === "drop");
    }

    function showDropErr(err) {
      $("drop-err").textContent = String(err?.message || err);
      $("drop-err").classList.remove("hidden");
    }

    function setStep(n) {
      [1, 2, 3].forEach((k) => {
        const row = $(`st-${k}`);
        row.classList.remove("active", "done");
        const ico = row.querySelector(".st-ico");
        if (k < n) { row.classList.add("done"); ico.textContent = "✓"; }
        else if (k === n) { row.classList.add("active"); ico.textContent = "●"; }
        else { ico.textContent = "○"; }
      });
    }

    async function apiPost(path, body) {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-DidItHappen-Token": BOOT.csrf_token },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
      return data;
    }

    function fileToB64(file) {
      return new Promise((resolve, reject) => {
        const fr = new FileReader();
        fr.onload = () => { const s = String(fr.result || ""); resolve(s.includes(",") ? s.split(",", 2)[1] : s); };
        fr.onerror = () => reject(new Error(`Could not read ${file.name}`));
        fr.readAsDataURL(file);
      });
    }

    // ONE-CLICK FULL FLOW: Ingest -> Find Rules -> Verify & Show Results
    $("btn-go").addEventListener("click", async () => {
      $("drop-err").classList.add("hidden");
      showView("run");
      setStep(1);
      const t0 = Date.now();
      const timer = setInterval(() => { $("t-elapsed").textContent = `${Math.floor((Date.now() - t0) / 1000)}s`; }, 500);
      try {
        const payloadFiles = [];
        for (const item of st.files) {
          payloadFiles.push({ name: item.file.name, role: item.role, content_b64: await fileToB64(item.file) });
        }
        const ing = await apiPost("/api/ingest", { files: payloadFiles, ocr: true });
        st.sid = ing.session_id;

        setStep(2);
        let rb = st.customRulebook;
        st.coverage = null;
        st.contractClauses = [];
        if (!rb) {
          const draft = await apiPost("/api/create-rulebook", {
            session_id: st.sid,
            backend: $("backend").value,
            ollama_model: $("ollama-model").value,
          });
          rb = draft.rulebook;
          st.coverage = draft.coverage_summary || null;
          st.contractClauses = draft.contract_clauses || [];
        }
        st.rulebook = rb;
        if (!rb || !(rb.rules || []).length) {
          throw new Error("No billing or contract rules matched these files. Try dropping both a contract PDF and a pay app or spreadsheet.");
        }

        setStep(3);
        const aud = await apiPost("/api/audit", {
          session_id: st.sid,
          rulebook: rb,
          backend: $("backend").value,
        });
        if (!aud.ok && aud.validation_errors?.length) {
          throw new Error(aud.validation_errors.join("; "));
        }
        hydrateResults(aud);
        showView("results");
      } catch (err) {
        showView("drop");
        showDropErr(err);
      } finally {
        clearInterval(timer);
      }
    });

    function hydrateResults(aud) {
      st.audit = aud;
      st.findings = (aud.findings || []).slice().sort((a, b) => Number(b.overcharge_usd || 0) - Number(a.overcharge_usd || 0));
      st.reviews = {};
      st.findings.forEach((f) => {
        st.reviews[f.finding_id] = { status: f.bucket === "HIGH_CONFIDENCE" ? "dispute" : "pending", note: "" };
      });
      st.filter = "all";
      st.selectedIdx = 0;

      const rules = (st.rulebook && st.rulebook.rules) || [];
      $("btn-rules-toggle").textContent = `Checks Triggered (${rules.length})`;
      $("rules-list").innerHTML = rules.map((r) => `
        <label class="rule-item">
          <input type="checkbox" class="rule-chk" value="${esc(r.rule_id)}" checked />
          <div><strong>${esc(r.title || r.rule_id)}</strong><div class="sub-hint">${esc((r.contract_citation || {}).clause_ref || "")}</div></div>
        </label>`).join("");

      const clauses = st.contractClauses || [];
      if (clauses.length) {
        $("clauses-drop").classList.remove("hidden");
        $("clauses-sum").textContent = `All Key Contract Clauses Read (${clauses.length} clauses across ${st.coverage?.pages_total || "all"} pages)`;
        $("clauses-list").innerHTML = clauses.map((c) => {
          const pg = Array.isArray(c.pages) && c.pages.length ? `p.${c.pages.join(",")}` : "";
          return `<div class="clause-row"><strong>${esc(c.clause_ref || c.title || "Clause")}</strong> <span class="sub-hint">${esc(pg)}</span>${c.verbatim_quote ? `<div class="clause-q">“${esc(c.verbatim_quote)}”</div>` : ""}</div>`;
        }).join("");
      } else {
        $("clauses-drop").classList.add("hidden");
      }

      $("a-html").href = aud.artifact_urls.html;
      $("a-csv").href = aud.artifact_urls.csv;
      renderSummaryBar();
      renderIssueList();
      renderDetail();
    }

    function filteredFindings() {
      return st.findings.filter((f) => {
        const rv = st.reviews[f.finding_id] || { status: "pending" };
        if (st.filter === "high") return f.bucket === "HIGH_CONFIDENCE";
        if (st.filter === "dispute") return rv.status === "dispute";
        if (st.filter === "ignored") return rv.status === "ignored";
        return true;
      });
    }

    function renderSummaryBar() {
      const disputed = st.findings.filter((f) => (st.reviews[f.finding_id] || {}).status === "dispute");
      const total = disputed.reduce((s, f) => s + Number(f.overcharge_usd || 0), 0);
      $("res-amt").textContent = `${fmtUsd(total)} to dispute`;
      const ver = st.audit?.verified_citations_count ?? 0;
      const tot = st.findings.length;
      const pgTxt = st.coverage?.pages_total ? `${st.coverage.pages_total} pages scanned · ` : "";
      $("res-meta").textContent = tot
        ? `${pgTxt}${tot} issue${tot === 1 ? "" : "s"} found · ${ver} verified contract quote${ver === 1 ? "" : "s"} · ${(Number(st.audit?.runtime_ms || 0) / 1000).toFixed(1)}s`
        : `${pgTxt}No billing issues found.`;
    }

    function renderIssueList() {
      const items = filteredFindings();
      if (!items.length) {
        $("issue-list").innerHTML = `<div class="detail-empty" style="padding:40px 16px">No issues in this view.</div>`;
        return;
      }
      if (st.selectedIdx >= items.length) st.selectedIdx = 0;
      $("issue-list").innerHTML = items.map((f, i) => {
        const rv = st.reviews[f.finding_id] || { status: "pending" };
        const sevCls = f.severity === "high" ? "sev-high" : "sev-med";
        const badgeTxt = rv.status === "dispute" ? "Dispute" : (rv.status === "ignored" ? "Ignored" : "Review");
        const niceCat = String(f.category || "Issue").replace(/_/g, " ");
        return `
          <button type="button" class="issue-card ${i === st.selectedIdx ? "sel" : ""} ${rv.status === "ignored" ? "dim" : ""}" data-idx="${i}">
            <div class="ic-top">
              <span class="ic-amt num"><span class="sev-dot ${sevCls}"></span>${fmtUsd(f.overcharge_usd)}</span>
              <span class="badge ${rv.status}">${badgeTxt}</span>
            </div>
            <div class="ic-title">${esc(f.summary || niceCat)}</div>
            <div class="ic-sub"><span>${esc(f.record_id || "")}</span><span>${esc(niceCat)}</span></div>
          </button>`;
      }).join("");
    }

    function renderDetail() {
      const items = filteredFindings();
      const f = items[st.selectedIdx];
      if (!f) {
        $("detail-pane").innerHTML = `<div class="detail-empty">All clear — no billing issues to review.</div>`;
        return;
      }
      const rv = st.reviews[f.finding_id] || { status: "pending", note: "" };
      const cit = f.citation || {};
      const pages = Array.isArray(cit.pages) && cit.pages.length ? `p.${cit.pages.join(",")}` : "";
      const quote = cit.verified_quote || cit.claimed_quote || "";
      const catLabel = String(f.category || "Finding").replace(/_/g, " ");
      $("detail-pane").innerHTML = `
        <div class="detail-eyebrow">${esc(catLabel)} · ${esc(f.record_id || "")}</div>
        <div class="detail-head">
          <h2>${esc(cit.clause_ref || catLabel)}</h2>
          <span class="detail-amt num">${fmtUsd(f.overcharge_usd)}</span>
        </div>
        <p class="detail-summary">${esc(f.summary || "")}</p>
        ${f.formula ? `<div class="math-box">${esc(f.formula)}</div>` : ""}
        <div class="proof-box">
          <div class="proof-hdr">
            <span><strong>${esc(cit.doc || "Contract")}</strong> ${esc(pages)}</span>
            <span class="${cit.verified ? "proof-ver" : "proof-unver"}">${cit.verified ? "✓ Exact PDF quote verified" : "Check quote"}</span>
          </div>
          <blockquote class="proof-quote">${esc(quote || "No quote attached.")}</blockquote>
        </div>
        <div class="decision-bar">
          <button id="d-approve" class="btn ${rv.status === "dispute" ? "ok" : ""}" type="button">Include in Dispute <span class="kbd">A</span></button>
          <button id="d-ignore" class="btn ${rv.status === "ignored" ? "primary" : ""}" type="button">Ignore <span class="kbd">D</span></button>
        </div>
        <input id="d-note" class="note-inp" type="text" placeholder="Add an optional note for the contractor…" value="${esc(rv.note || "")}" />
        <details class="raw-src">
          <summary style="cursor:pointer">Source row &amp; technical details</summary>
          <pre>${esc(JSON.stringify({ source_file: f.source_file, source_row: f.source_row, rule_id: f.rule_id, confidence: f.confidence, evidence: f.evidence }, null, 2))}</pre>
        </details>
      `;

      $("d-approve").addEventListener("click", () => setDecision("dispute"));
      $("d-ignore").addEventListener("click", () => setDecision("ignored"));
      $("d-note").addEventListener("input", (e) => { st.reviews[f.finding_id].note = e.target.value; });
    }

    function setDecision(status) {
      const items = filteredFindings();
      const f = items[st.selectedIdx];
      if (!f) return;
      st.reviews[f.finding_id].status = status;
      renderSummaryBar();
      renderIssueList();
      renderDetail();
    }

    $("issue-list").addEventListener("click", (e) => {
      const c = e.target.closest("[data-idx]");
      if (!c) return;
      st.selectedIdx = Number(c.dataset.idx);
      renderIssueList();
      renderDetail();
    });

    $("filter-bar").addEventListener("click", (e) => {
      const b = e.target.closest("[data-f]");
      if (!b) return;
      st.filter = b.dataset.f;
      st.selectedIdx = 0;
      document.querySelectorAll(".fpill").forEach((el) => el.classList.toggle("on", el === b));
      renderIssueList();
      renderDetail();
    });

    // Keyboard-first Linear navigation (J/K or Up/Down, A dispute, D ignore)
    document.addEventListener("keydown", (e) => {
      if ($("v-results").classList.contains("hidden")) return;
      if (e.target && ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return;
      const items = filteredFindings();
      if (!items.length) return;
      if (e.key === "j" || e.key === "ArrowDown") { e.preventDefault(); st.selectedIdx = Math.min(items.length - 1, st.selectedIdx + 1); renderIssueList(); renderDetail(); }
      else if (e.key === "k" || e.key === "ArrowUp") { e.preventDefault(); st.selectedIdx = Math.max(0, st.selectedIdx - 1); renderIssueList(); renderDetail(); }
      else if (e.key.toLowerCase() === "a") { e.preventDefault(); setDecision("dispute"); }
      else if (e.key.toLowerCase() === "d") { e.preventDefault(); setDecision("ignored"); }
    });

    // Rules drawer toggle + instant re-run
    $("btn-rules-toggle").addEventListener("click", () => $("rules-drawer").classList.toggle("hidden"));
    $("btn-rerun").addEventListener("click", async () => {
      const enabled = Array.from(document.querySelectorAll(".rule-chk:checked")).map((el) => el.value);
      if (!enabled.length) return;
      $("btn-rerun").disabled = true;
      try {
        const aud = await apiPost("/api/audit", {
          session_id: st.sid,
          rulebook: st.rulebook,
          enabled_rule_ids: enabled,
          backend: $("backend").value,
        });
        $("rules-drawer").classList.add("hidden");
        hydrateResults(aud);
      } catch (err) { alert(err.message || err); }
      finally { $("btn-rerun").disabled = false; }
    });

    // 1-Click Dispute Memo Download
    $("btn-dispute").addEventListener("click", () => {
      const chosen = st.findings.filter((f) => (st.reviews[f.finding_id] || {}).status === "dispute");
      const total = chosen.reduce((s, f) => s + Number(f.overcharge_usd || 0), 0);
      const today = new Date().toISOString().slice(0, 10);
      const lines = [
        "PAYMENT APPLICATION / BILLING DISPUTE NOTICE",
        `Date: ${today}`,
        `Total Disputed Amount: ${fmtUsd(total)} (${chosen.length} item${chosen.length === 1 ? "" : "s"})`,
        `Audit Receipt: sha256:${st.audit?.receipt_sha256 || "n/a"}`,
        "",
        "Please review and revise the following flagged billing items prior to approval:",
        "",
      ];
      chosen.forEach((f, idx) => {
        const cit = f.citation || {};
        const rv = st.reviews[f.finding_id] || {};
        const pgs = Array.isArray(cit.pages) && cit.pages.length ? `p.${cit.pages.join(",")}` : "";
        lines.push(`${idx + 1}. [${f.record_id || f.finding_id}] ${fmtUsd(f.overcharge_usd)} — ${f.summary || f.category}`);
        if (f.formula) lines.push(`   Math: ${f.formula}`);
        if (cit.clause_ref || cit.doc) lines.push(`   Contract: ${[cit.clause_ref, cit.doc, pgs].filter(Boolean).join(" | ")}`);
        if (cit.verified_quote || cit.claimed_quote) lines.push(`   Quote: "${cit.verified_quote || cit.claimed_quote}"`);
        if (rv.note) lines.push(`   Note: ${rv.note}`);
        lines.push("");
      });
      const blob = new Blob([lines.join("\r\n")], { type: "text/plain;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "didithappen_dispute_memo.txt";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });

    function resetAll() {
      st.files = []; st.sid = null; st.rulebook = null; st.audit = null; st.findings = []; st.reviews = {};
      $("drop-err").classList.add("hidden");
      $("rules-drawer").classList.add("hidden");
      renderFiles();
      showView("drop");
    }
    $("home-btn").addEventListener("click", resetAll);
    $("reset-btn").addEventListener("click", resetAll);
  </script>
</body>
</html>
"""

def make_handler(app: DidItHappenUIApp) -> type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # pragma: no cover
            return

        def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            self._send_bytes(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _check_csrf_and_origin(self) -> None:
            token = self.headers.get("X-DidItHappen-Token", "")
            if not secrets.compare_digest(token, app.csrf_token):
                raise PermissionError("Invalid or missing CSRF token.")
            origin = self.headers.get("Origin")
            if origin:
                parsed = urlparse(origin)
                ohost = (parsed.hostname or "").lower()
                req_host = (self.headers.get("Host") or "").split(":", 1)[0].lower()
                is_local = ohost in ("127.0.0.1", "localhost", "::1")
                is_private_same_host = bool(req_host and ohost == req_host) and (
                    ohost.endswith(".ts.net")
                    or ohost.startswith(("100.", "192.168.", "10.", "172."))
                    or "." not in ohost
                )
                if not (is_local or is_private_same_host):
                    raise PermissionError(f"Cross-origin POST rejected: {origin}")

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/" or path == "/index.html":
                    self._send_bytes(200, app.render_index_html().encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/api/health":
                    self._send_json(200, {"ok": True, "engine": "DidItHappen"})
                    return
                if path.startswith("/api/example-rulebook/"):
                    rb_id = path[len("/api/example-rulebook/") :].strip("/")
                    self._send_json(200, app.handle_load_example_rulebook(rb_id))
                    return
                m = re.match(r"^/api/session/([a-f0-9]{16,32})/artifact/([A-Za-z0-9._-]+)$", path)
                if m:
                    data, ctype = app.get_artifact(m.group(1), m.group(2))
                    self._send_bytes(200, data, ctype)
                    return
                self._send_json(404, {"ok": False, "error": "Not found"})
            except FileNotFoundError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                self._check_csrf_and_origin()
                clen = int(self.headers.get("Content-Length") or 0)
                if clen <= 0 or clen > MAX_REQUEST_BYTES:
                    raise ValueError(f"Invalid request body size: {clen}")
                raw = self.rfile.read(clen)
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("JSON object body required.")

                if path == "/api/ingest":
                    self._send_json(200, app.handle_ingest(payload))
                    return
                if path == "/api/create-rulebook":
                    self._send_json(200, app.handle_create_rulebook(payload))
                    return
                if path == "/api/audit":
                    self._send_json(200, app.handle_audit(payload))
                    return
                self._send_json(404, {"ok": False, "error": "Unknown API endpoint"})
            except PermissionError as exc:
                self._send_json(403, {"ok": False, "error": str(exc)})
            except FileNotFoundError as exc:
                self._send_json(404, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return _Handler


class _ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def serve_ui(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    env_file: str | Path | None = None,
    work_root: str | Path | None = None,
    open_browser: bool = True,
) -> int:
    """Start the local DidItHappen web UI server."""
    persisted_root = Path(work_root).expanduser().resolve() if work_root else (Path.home() / ".didithappen" / "sessions")
    app = DidItHappenUIApp(env_file=env_file, work_root=persisted_root)
    server = _ReusableThreadingHTTPServer((host, int(port)), make_handler(app))
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"DidItHappen local UI running at {url} (100% offline, Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        app.close()
    return 0
