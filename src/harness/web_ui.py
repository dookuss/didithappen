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
        return {
            "ok": report.failed_rules_count == 0,
            "session_id": sid,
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


_UI_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DidItHappen — Local Forensic Audit</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #fafafa; --card: #ffffff; --border: #e5e7eb; --fg: #111827; --muted: #6b7280;
      --primary: #111827; --primary-fg: #ffffff; --ok: #059669; --warn: #d97706; --err: #dc2626;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b0d12; --card: #13161e; --border: #232836; --fg: #f3f4f6; --muted: #9ca3af;
        --primary: #f3f4f6; --primary-fg: #0b0d12; --ok: #34d399; --warn: #fbbf24; --err: #f87171;
      }
    }
    * { box-sizing: border-box; }
    body { margin: 0; font: 14px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--fg); }
    .wrap { max-width: 1080px; margin: 0 auto; padding: 28px 20px 64px; }
    header { display: flex; align-items: center; justify-content: space-between; gap: 16px; padding-bottom: 24px; }
    .brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 15px; cursor: pointer; background: none; border: 0; color: inherit; padding: 0; }
    .mark { width: 28px; height: 28px; border-radius: 8px; background: var(--primary); color: var(--primary-fg); display: inline-flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 700; }
    .controls { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
    select, input[type=text] { background: var(--card); color: var(--fg); border: 1px solid var(--border); border-radius: 8px; padding: 6px 10px; font-size: 12px; }
    .hero { text-align: center; max-width: 540px; margin: 18px auto 28px; }
    .hero h1 { font-size: 24px; letter-spacing: -0.02em; margin: 0 0 8px; }
    .hero p { margin: 0; color: var(--muted); font-size: 13px; }
    .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; max-width: 780px; margin: 0 auto; }
    .drop { display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; border: 1.5px dashed var(--border); border-radius: 16px; background: var(--card); padding: 38px 20px; cursor: pointer; transition: border-color .15s, transform .15s; }
    .drop:hover, .drop.over { border-color: var(--primary); transform: scale(1.01); }
    .drop strong { font-size: 14px; margin-bottom: 4px; }
    .drop span { font-size: 12px; color: var(--muted); }
    .files { margin-top: 8px; display: flex; flex-direction: column; gap: 6px; }
    .chip { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--card); font-size: 12px; }
    .chip button { border: 0; background: none; color: var(--muted); cursor: pointer; font-size: 14px; }
    .chip button:hover { color: var(--err); }
    .actions { display: flex; flex-direction: column; align-items: center; gap: 12px; margin-top: 24px; }
    .btn { border: 1px solid var(--border); background: var(--card); color: var(--fg); border-radius: 10px; padding: 9px 16px; font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 6px; }
    .btn.primary { background: var(--primary); color: var(--primary-fg); border-color: var(--primary); }
    .btn:disabled { opacity: 0.4; cursor: not-allowed; }
    .card { border: 1px solid var(--border); border-radius: 14px; background: var(--card); padding: 20px; }
    .hidden { display: none !important; }
    .errbox { margin-top: 14px; padding: 10px 14px; border-radius: 10px; border: 1px solid var(--err); color: var(--err); font-size: 12px; }
    .rule-row { display: flex; align-items: flex-start; gap: 10px; padding: 12px 0; border-bottom: 1px solid var(--border); }
    .rule-row:last-child { border-bottom: 0; }
    .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    .muted { color: var(--muted); font-size: 12px; }
    .ok { color: var(--ok); }
    .warn { color: var(--warn); }
    .quote { margin: 6px 0 0; padding: 8px 10px; border-left: 2px solid var(--ok); background: var(--bg); border-radius: 6px; font-size: 12px; font-style: italic; }
    .topbar-res { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
    iframe.packet { width: 100%; height: 76vh; border: 1px solid var(--border); border-radius: 14px; background: #fff; }
    .row-inline { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
    .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; border: 1px solid var(--border); background: var(--card); font-size: 12px; color: var(--fg); }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok); display: inline-block; }
    details.adv { position: relative; }
    details.adv summary { list-style: none; cursor: pointer; padding: 4px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--card); color: var(--muted); font-size: 12px; }
    details.adv summary::-webkit-details-marker { display: none; }
    details.adv .adv-pop { position: absolute; right: 0; top: 32px; z-index: 20; min-width: 260px; padding: 12px; border-radius: 12px; border: 1px solid var(--border); background: var(--card); box-shadow: 0 8px 24px rgba(0,0,0,.14); display: flex; flex-direction: column; gap: 8px; }
    .prog-wrap { width: 100%; max-width: 520px; margin-top: 8px; }
    .prog-bar { height: 6px; border-radius: 999px; background: var(--border); overflow: hidden; }
    .prog-fill { height: 100%; width: 35%; border-radius: 999px; background: var(--primary); animation: slide 1.3s ease-in-out infinite; }
    @keyframes slide { 0% { transform: translateX(-110%); } 100% { transform: translateX(310%); } }
    .prog-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-top: 6px; font-size: 12px; color: var(--muted); }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <button id="home-btn" class="brand" type="button">
        <span class="mark">DH</span>
        <span>DidItHappen</span>
      </button>
      <div class="controls">
        <span class="pill"><span class="dot"></span>Private Local Mode ($0.00)</span>
        <details class="adv">
          <summary>Advanced</summary>
          <div class="adv-pop">
            <label class="muted">Audit Engine</label>
            <select id="backend">
              <option value="modernbert">Offline · ModernBERT v2 + Ollama ($0.00)</option>
              <option value="heuristic">Offline · Heuristic + Ollama ($0.00)</option>
              <option value="laya">Offline · Laya 421M + Ollama ($0.00)</option>
              <option value="gemini_decision_2">Cloud · Gemini API</option>
            </select>
            <label class="muted">Local Ollama Model</label>
            <select id="ollama-model" title="Local Ollama model"></select>
          </div>
        </details>
        <button id="reset-btn" class="btn hidden" type="button" style="padding:5px 10px;font-size:12px">New audit</button>
      </div>
    </header>

    <!-- PHASE 1: DROP FILES -->
    <main id="p-drop">
      <div class="hero">
        <h1>Check any records against any contract.</h1>
        <p>Drop your contract PDF and messy spreadsheets/scans. Runs 100% offline ($0.00) on your own machine.</p>
      </div>

      <div class="grid2">
        <div>
          <label id="z-contract" class="drop">
            <strong>Drop contract or policy</strong>
            <span>PDF, DOCX, TXT, MD, or JSON</span>
            <input id="i-contract" type="file" accept=".pdf,.docx,.txt,.md,.json" multiple hidden />
          </label>
          <div id="l-contract" class="files"></div>
        </div>
        <div>
          <label id="z-other" class="drop">
            <strong>Drop everything else</strong>
            <span>CSV, XLSX, SQLite, OCR PDF, DOCX, JSON</span>
            <input id="i-other" type="file" accept=".xlsx,.csv,.sqlite,.db,.pdf,.docx,.json,.txt" multiple hidden />
          </label>
          <div id="l-other" class="files"></div>
        </div>
      </div>

      <div class="actions">
        <div class="row-inline">
          <button id="btn-ingest" class="btn primary" type="button" disabled>Ingest &amp; Continue</button>
        </div>
        <div id="drop-prog" class="prog-wrap hidden">
          <div class="prog-bar"><div class="prog-fill"></div></div>
          <div class="prog-row"><span id="drop-status"></span><span id="drop-elapsed" class="mono">0s</span></div>
        </div>
        <div id="drop-err" class="errbox hidden"></div>
      </div>
    </main>

    <!-- PHASE 2: 60-SECOND HUMAN GATE -->
    <section id="p-gate" class="hidden">
      <div class="card" style="margin-bottom:16px">
        <div class="topbar-res">
          <div>
            <strong id="gate-title">Ingested workspace ready</strong>
            <div id="gate-sub" class="muted"></div>
          </div>
          <div class="row-inline">
            <select id="example-rb"><option value="">Load example rulebook…</option></select>
            <label class="btn" style="padding:7px 12px;font-size:12px">
              Upload rulebook JSON
              <input id="i-rb" type="file" accept=".json" hidden />
            </label>
            <button id="btn-auto-rb" class="btn primary" type="button" style="padding:7px 12px;font-size:12px">Auto-Compile Rules</button>
          </div>
        </div>
        <div id="gate-prog" class="prog-wrap hidden" style="max-width:none;margin-top:12px">
          <div class="prog-bar"><div class="prog-fill"></div></div>
          <div class="prog-row"><span id="gate-status"></span><span id="gate-elapsed" class="mono">0s</span></div>
        </div>
        <div id="gate-err" class="errbox hidden"></div>
      </div>

      <div id="rules-card" class="card hidden">
        <div class="topbar-res">
          <div>
            <strong>60-Second Human Gate — Approve Rules</strong>
            <div id="cov-line" class="muted"></div>
          </div>
          <button id="btn-run-audit" class="btn primary" type="button">Run Deterministic Audit</button>
        </div>
        <div id="rules-list"></div>
        <div id="unmapped-wrap" class="hidden" style="margin-top:16px;padding-top:14px;border-top:1px solid var(--border)">
          <strong class="warn" style="font-size:12px">Explicitly Unmapped Clauses (Zero Silent Drops)</strong>
          <div id="unmapped-list" class="muted" style="margin-top:6px"></div>
        </div>
      </div>
    </section>

    <!-- PHASE 3: LIVE PROOF PACKET -->
    <section id="p-results" class="hidden">
      <div class="topbar-res">
        <div>
          <strong id="res-head" style="font-size:18px"></strong>
          <div id="res-sub" class="muted"></div>
        </div>
        <div class="row-inline">
          <a id="a-html" class="btn primary" target="_blank" rel="noopener">Open Full Packet</a>
          <a id="a-csv" class="btn" download="audit_export.csv">CSV</a>
          <a id="a-json" class="btn" download="audit_report.json">JSON</a>
        </div>
      </div>
      <iframe id="packet-frame" class="packet" title="DidItHappen Proof Packet"></iframe>
    </section>
  </div>

  <script id="boot-meta" type="application/json">__BOOT_META__</script>
  <script>
    const BOOT = JSON.parse(document.getElementById("boot-meta").textContent);
    const st = { contracts: [], others: [], sid: null, rulebook: null, checklist: [], unmapped: [] };
    const $ = (id) => document.getElementById(id);
    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

    const caps = BOOT.offline_caps || {};
    const oSel = $("ollama-model");
    const oModels = (caps.ollama_models && caps.ollama_models.length) ? caps.ollama_models : ["qwen2.5-coder:7b"];
    oModels.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      opt.textContent = m;
      oSel.appendChild(opt);
    });
    if (caps.default_ollama_model) oSel.value = caps.default_ollama_model;

    if (caps.modernbert_ok && caps.ollama_ok) {
      $("backend").value = "modernbert";
    } else if (caps.ollama_ok) {
      $("backend").value = "heuristic";
    } else if (BOOT.has_gemini_key) {
      $("backend").value = "gemini_decision_2";
    } else {
      $("backend").value = "heuristic";
    }
    const syncOllamaVis = () => oSel.classList.toggle("hidden", $("backend").value === "gemini_decision_2");
    $("backend").addEventListener("change", syncOllamaVis);
    syncOllamaVis();

    (BOOT.example_rulebooks || []).forEach((rb) => {
      const opt = document.createElement("option");
      opt.value = rb.id;
      opt.textContent = `${rb.title} (${rb.domain})`;
      $("example-rb").appendChild(opt);
    });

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
        fr.onload = () => {
          const s = String(fr.result || "");
          resolve(s.includes(",") ? s.split(",", 2)[1] : s);
        };
        fr.onerror = () => reject(new Error(`Failed to read ${file.name}`));
        fr.readAsDataURL(file);
      });
    }

    function renderChips() {
      const draw = (el, arr, key) => {
        el.innerHTML = arr.map((f, i) => `<div class="chip"><span>${esc(f.name)}</span><button type="button" data-rm="${key}:${i}">×</button></div>`).join("");
      };
      draw($("l-contract"), st.contracts, "contracts");
      draw($("l-other"), st.others, "others");
      $("btn-ingest").disabled = (st.contracts.length + st.others.length) === 0;
    }

    function wireZone(zId, iId, key) {
      const z = $(zId), inp = $(iId);
      inp.addEventListener("change", (e) => {
        Array.from(e.target.files || []).forEach((f) => st[key].push(f));
        inp.value = ""; renderChips();
      });
      ["dragenter", "dragover"].forEach((ev) => z.addEventListener(ev, (e) => { e.preventDefault(); z.classList.add("over"); }));
      ["dragleave", "drop"].forEach((ev) => z.addEventListener(ev, (e) => { e.preventDefault(); z.classList.remove("over"); }));
      z.addEventListener("drop", (e) => {
        Array.from(e.dataTransfer?.files || []).forEach((f) => st[key].push(f));
        renderChips();
      });
    }
    wireZone("z-contract", "i-contract", "contracts");
    wireZone("z-other", "i-other", "others");

    document.addEventListener("click", (e) => {
      const rm = e.target.closest("[data-rm]");
      if (rm) {
        const [k, idx] = rm.dataset.rm.split(":");
        st[k].splice(Number(idx), 1);
        renderChips();
      }
    });

    function showPhase(name) {
      $("p-drop").classList.toggle("hidden", name !== "drop");
      $("p-gate").classList.toggle("hidden", name !== "gate");
      $("p-results").classList.toggle("hidden", name !== "results");
      $("reset-btn").classList.toggle("hidden", name === "drop");
    }

    function renderGateRules(rb, cov, unmapped, checklist, stats) {
      st.rulebook = rb;
      $("rules-card").classList.remove("hidden");
      const rules = rb.rules || [];
      const chkById = {};
      (checklist || []).forEach((c) => { chkById[c.rule_id] = c; });
      const wallTxt = stats && stats.wall_ms ? ` · ${(stats.wall_ms / 1000).toFixed(1)}s · $${Number(stats.total_cost_usd || 0).toFixed(2)}` : "";
      $("cov-line").textContent = cov
        ? `Screened ${cov.pages_screened}/${cov.pages_total} pages (${cov.page_coverage_pct}%) · ${rules.length} compiled rules (${cov.verified_rule_citations ?? rules.length} verified quotes) · ${(unmapped || []).length} unmapped${wallTxt}`
        : `${rules.length} rules loaded from ${rb.rulebook_id || "rulebook"}`;
      $("rules-list").innerHTML = rules.map((r) => {
        const cite = r.contract_citation || {};
        const chk = chkById[r.rule_id] || {};
        const verBadge = chk.citation_verified === true
          ? `<span class="ok">✓ Verified PDF quote</span>`
          : (chk.citation_verified === false ? `<span class="warn">⚠ Unverified quote</span>` : "");
        const hitsTxt = (chk.dry_run_hits !== undefined)
          ? ` · <span>${chk.dry_run_hits} preview hit(s) ($${Number(chk.dry_run_exposure_usd || 0).toLocaleString("en-US", { minimumFractionDigits: 2 })})</span>`
          : "";
        const q = cite.verbatim_quote ? `<div class="quote">“${esc(cite.verbatim_quote)}” — ${esc(cite.clause_ref || "")} p.${esc((cite.pages || []).join(","))}</div>` : "";
        return `
          <label class="rule-row">
            <input type="checkbox" class="rule-chk" value="${esc(r.rule_id)}" checked />
            <div style="flex:1;min-width:0">
              <div><strong>${esc(r.title || r.rule_id)}</strong> <span class="mono muted">${esc(r.check_type)} · ${esc(r.severity || "medium")}</span> ${verBadge}<span class="muted">${hitsTxt}</span></div>
              ${q}
            </div>
          </label>`;
      }).join("");
      if (unmapped && unmapped.length) {
        $("unmapped-wrap").classList.remove("hidden");
        $("unmapped-list").innerHTML = unmapped.map((u) => `<div style="margin-bottom:6px">• <strong>${esc(u.clause_ref || u.title)}</strong>: ${esc(u.reason)}</div>`).join("");
      } else {
        $("unmapped-wrap").classList.add("hidden");
      }
    }

    function startProgress(prefix, msg) {
      const wrap = $(`${prefix}-prog`), txt = $(`${prefix}-status`), el = $(`${prefix}-elapsed`);
      const t0 = Date.now();
      txt.textContent = msg;
      el.textContent = "0s";
      wrap.classList.remove("hidden");
      const timer = setInterval(() => { el.textContent = `${Math.floor((Date.now() - t0) / 1000)}s`; }, 500);
      return () => { clearInterval(timer); wrap.classList.add("hidden"); txt.textContent = ""; };
    }

    $("btn-ingest").addEventListener("click", async () => {
      $("drop-err").classList.add("hidden");
      $("btn-ingest").disabled = true;
      const stopProg = startProgress("drop", "Reading contract pages & spreadsheets into local SQLite…");
      try {
        const payloadFiles = [];
        for (const f of st.contracts) payloadFiles.push({ name: f.name, role: "contract", content_b64: await fileToB64(f) });
        for (const f of st.others) payloadFiles.push({ name: f.name, role: "other", content_b64: await fileToB64(f) });
        const data = await apiPost("/api/ingest", { files: payloadFiles, ocr: true });
        st.sid = data.session_id;
        $("gate-title").textContent = `Ingested ${data.stats.files_ingested} file(s) · ${data.stats.total_rows} rows · ${data.stats.total_pages} PDF pages`;
        $("gate-sub").textContent = `Tables: ${(data.tables || []).join(", ") || "none"} · Docs: ${(data.documents || []).join(", ") || "none"}`;
        showPhase("gate");
      } catch (err) {
        $("drop-err").textContent = String(err.message || err);
        $("drop-err").classList.remove("hidden");
      } finally {
        stopProg();
        $("btn-ingest").disabled = false;
      }
    });

    $("example-rb").addEventListener("change", async (e) => {
      const id = e.target.value;
      if (!id) return;
      $("gate-err").classList.add("hidden");
      try {
        const res = await fetch(`/api/example-rulebook/${encodeURIComponent(id)}`);
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Failed to load rulebook");
        renderGateRules(data.rulebook, null, []);
      } catch (err) {
        $("gate-err").textContent = String(err.message || err);
        $("gate-err").classList.remove("hidden");
      }
    });

    $("i-rb").addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      if (!f) return;
      $("gate-err").classList.add("hidden");
      try {
        const rb = JSON.parse(await f.text());
        renderGateRules(rb, null, []);
      } catch (err) {
        $("gate-err").textContent = `Invalid JSON rulebook: ${err.message}`;
        $("gate-err").classList.remove("hidden");
      }
      e.target.value = "";
    });

    $("btn-auto-rb").addEventListener("click", async () => {
      $("gate-err").classList.add("hidden");
      $("btn-auto-rb").disabled = true;
      const stopProg = startProgress("gate", "Reading contract clauses & verifying math/cap rules locally…");
      try {
        const data = await apiPost("/api/create-rulebook", {
          session_id: st.sid,
          backend: $("backend").value,
          ollama_model: $("ollama-model").value,
        });
        renderGateRules(data.rulebook, data.coverage_summary, data.unmapped_clauses, data.human_gate_checklist, data.stats);
        if (data.validation_errors?.length) {
          $("gate-err").textContent = `Validation warnings: ${data.validation_errors.join("; ")}`;
          $("gate-err").classList.remove("hidden");
        }
      } catch (err) {
        $("gate-err").textContent = String(err.message || err);
        $("gate-err").classList.remove("hidden");
      } finally {
        stopProg();
        $("btn-auto-rb").disabled = false;
      }
    });

    $("btn-run-audit").addEventListener("click", async () => {
      $("gate-err").classList.add("hidden");
      $("btn-run-audit").disabled = true;
      const stopProg = startProgress("gate", "Running deterministic SQL checks & verifying PDF quotes…");
      try {
        const enabled = Array.from(document.querySelectorAll(".rule-chk:checked")).map((el) => el.value);
        const data = await apiPost("/api/audit", {
          session_id: st.sid,
          rulebook: st.rulebook,
          enabled_rule_ids: enabled,
          backend: $("backend").value,
        });
        if (!data.ok && data.validation_errors?.length) {
          throw new Error(`Rulebook validation failed: ${data.validation_errors.join("; ")}`);
        }
        $("res-head").textContent = `$${Number(data.total_flagged_exposure_usd || 0).toLocaleString("en-US", { minimumFractionDigits: 2 })} flagged · ${data.high_confidence_count} high confidence · ${data.needs_review_count} review`;
        $("res-sub").textContent = `${data.records_scanned} rule evaluations · ${data.verified_citations_count} verified PDF citations · ${data.failed_rules_count} failed rules · ${data.runtime_ms}ms`;
        $("a-html").href = data.artifact_urls.html;
        $("a-csv").href = data.artifact_urls.csv;
        $("a-json").href = data.artifact_urls.json;
        $("packet-frame").src = data.artifact_urls.html;
        showPhase("results");
      } catch (err) {
        $("gate-err").textContent = String(err.message || err);
        $("gate-err").classList.remove("hidden");
      } finally {
        stopProg();
        $("btn-run-audit").disabled = false;
      }
    });

    function resetAll() {
      st.contracts = []; st.others = []; st.sid = null; st.rulebook = null;
      $("rules-card").classList.add("hidden");
      $("drop-err").classList.add("hidden");
      $("gate-err").classList.add("hidden");
      $("example-rb").value = "";
      renderChips();
      showPhase("drop");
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
