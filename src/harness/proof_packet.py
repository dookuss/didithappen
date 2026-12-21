"""Adrian-Grade Clickable Proof Packet Renderer.

Generates 3 crisp, zero-bloat financial-audit deliverables from an `AuditReport`:
1. `proof_packet.html` -- Single self-contained offline HTML file (zero external CDNs,
                          dark/light financial-audit theme toggle, dense exception table,
                          instant search & filter pills, inline 3-part Audit Proof Drawer
                          on row click, localStorage Stage/Approve & Dismiss triage, and
                          1-click Export Reviewed CSV).
2. `audit_export.csv`  -- Clean flat spreadsheet ready for Excel / Google Sheets / CPA / counsel.
3. `audit_report.json` -- Complete machine-readable JSON with SHA-256 receipt & per-rule stats.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
from typing import Any

from ._util import atomic_write_text, escape_csv_formula
from .rulebook import AuditReport


def _as_report_dict(audit_report: AuditReport | dict[str, Any]) -> dict[str, Any]:
    if isinstance(audit_report, AuditReport):
        return audit_report.to_dict()
    if isinstance(audit_report, dict):
        return dict(audit_report)
    raise TypeError(f"Expected AuditReport or dict, got {type(audit_report).__name__}")


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Coerce possibly-None / non-numeric / non-finite values to float without raising."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(_safe_float(val, float(default)))
    except (TypeError, ValueError, OverflowError):
        return default


def _fmt_usd(amount: Any) -> str:
    val = _safe_float(amount)
    if val < 0:
        return f"-${abs(val):,.2f}"
    return f"${val:,.2f}"


def _fmt_cost(cost: Any) -> str:
    val = _safe_float(cost)
    if val == 0.0:
        return "$0.00"
    if val < 0.01:
        return f"${val:.4f}"
    return f"${val:,.2f}"


def _fmt_runtime(ms: Any) -> str:
    val = _safe_float(ms)
    if val < 1000.0:
        return f"{val:.0f}ms"
    return f"{val / 1000.0:.2f}s"


def _fmt_pages(pages: list[int] | None) -> str:
    if pages is not None and not isinstance(pages, (list, tuple)):
        pages = [pages]
    if not pages:
        return "—"
    if len(pages) == 1:
        return f"p.{pages[0]}"
    return "pp." + ",".join(str(p) for p in pages)


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safe for embedding inside <script type='application/json'>.

    Escapes `<`, `>`, `&` (and U+2028/U+2029) as JSON unicode escapes so neither
    `</script>` nor `<!--<script>` (which flips the HTML tokenizer into the
    "script data double escaped" state and swallows the rest of the page) can
    appear in the raw markup. The result is still valid JSON that decodes to the
    original strings.
    """
    raw = json.dumps(obj, ensure_ascii=False, default=str)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _failed_rules_count(report: dict[str, Any]) -> int:
    """Number of errored rules: `failed_rules_count` if present, else rule_summaries with an error."""
    rules = report.get("rule_summaries") or []
    counted = sum(1 for r in rules if isinstance(r, dict) and r.get("error"))
    explicit = report.get("failed_rules_count")
    if explicit is not None:
        return max(_safe_int(explicit), counted)
    return counted


def _threshold_labels(report: dict[str, Any]) -> tuple[str, str]:
    """Build HIGH_CONFIDENCE / NEEDS_REVIEW pill labels from the thresholds actually used."""
    highs: set[float] = set()
    reviews: set[float] = set()

    def _collect(src: Any) -> None:
        if not isinstance(src, dict):
            return
        if src.get("high_threshold") is not None:
            highs.add(round(_safe_float(src.get("high_threshold"), 0.85), 4))
        if src.get("review_threshold") is not None:
            reviews.add(round(_safe_float(src.get("review_threshold"), 0.35), 4))

    _collect(report)
    for r in report.get("rule_summaries") or []:
        _collect(r)
    for f in report.get("findings") or []:
        if isinstance(f, dict):
            _collect(f)
            _collect(f.get("s1_receipt"))

    if not highs and not reviews:
        return "High Confidence", "Needs Review"
    if len(highs) > 1 or len(reviews) > 1:
        return "High Confidence (per-rule thresholds)", "Needs Review (per-rule thresholds)"
    hi = next(iter(highs)) if highs else None
    lo = next(iter(reviews)) if reviews else None
    hc_label = f"High Confidence (>={hi:.2f})" if hi is not None else "High Confidence"
    if lo is not None and hi is not None:
        nr_label = f"Needs Review ({lo:.2f}\u2013{hi:.2f})"
    elif lo is not None:
        nr_label = f"Needs Review (>={lo:.2f})"
    else:
        nr_label = f"Needs Review (<{hi:.2f})"
    return hc_label, nr_label


def _report_storage_key(report: dict[str, Any]) -> str:
    receipt = str(report.get("receipt_sha256") or "").strip()
    if receipt:
        return receipt
    canon = json.dumps(report, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------

CSV_COLUMNS = [
    "finding_id",
    "severity",
    "bucket",
    "category",
    "rule_id",
    "rule_title",
    "record_id",
    "source_table",
    "source_file",
    "source_row",
    "exposure_usd",
    "confidence",
    "clause_ref",
    "doc_name",
    "pdf_pages",
    "citation_verified",
    "citation_status",
    "verbatim_quote",
    "formula",
    "summary",
    "s1_backend",
    "s1_probability",
    "review_status",
]


_CSV_NUMERIC_COLUMNS = {"exposure_usd", "confidence", "s1_probability", "citation_verified"}


def _build_csv_text(report: dict[str, Any]) -> str:
    findings = report.get("findings") or []
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for f in findings:
        if not isinstance(f, dict):
            continue
        cit = f.get("citation") or {}
        s1 = f.get("s1_receipt") or {}
        pages = cit.get("pages") or []
        prob = s1.get("probability") if isinstance(s1, dict) else None
        row = {
            "finding_id": f.get("finding_id", ""),
            "severity": f.get("severity", ""),
            "bucket": f.get("bucket", ""),
            "category": f.get("category", ""),
            "rule_id": f.get("rule_id", ""),
            "rule_title": f.get("rule_title", ""),
            "record_id": f.get("record_id", ""),
            "source_table": f.get("source_table", ""),
            "source_file": f.get("source_file", ""),
            "source_row": "" if f.get("source_row") is None else f.get("source_row"),
            "exposure_usd": f"{_safe_float(f.get('overcharge_usd')):.2f}",
            "confidence": f"{_safe_float(f.get('confidence')):.4f}",
            "clause_ref": cit.get("clause_ref", ""),
            "doc_name": cit.get("doc", ""),
            "pdf_pages": ",".join(str(p) for p in pages) if isinstance(pages, list) else str(pages),
            "citation_verified": "true" if cit.get("verified") else "false",
            "citation_status": cit.get("verification_status", ""),
            "verbatim_quote": cit.get("verified_quote") or cit.get("claimed_quote") or "",
            "formula": f.get("formula", ""),
            "summary": f.get("summary", ""),
            "s1_backend": s1.get("backend", "") if isinstance(s1, dict) else "",
            "s1_probability": f"{_safe_float(prob):.4f}" if prob is not None else "",
            "review_status": "PENDING",
        }
        # CWE-1236: neutralize formula-leading text cells (= + - @ TAB CR + fullwidth forms).
        for key, val in list(row.items()):
            if key in _CSV_NUMERIC_COLUMNS:
                continue  # formatted numbers produced above (may legitimately start with "-")
            row[key] = escape_csv_formula(val)
        writer.writerow(row)
    return buf.getvalue()


def _write_csv(report: dict[str, Any], csv_path: Path) -> None:
    atomic_write_text(csv_path, _build_csv_text(report))


# ---------------------------------------------------------------------------
# Self-Contained Offline HTML Renderer
# ---------------------------------------------------------------------------


# Static inline JS (no Python interpolation) so its SHA-256 can be pinned in the CSP.
_INLINE_JS = r"""(function() {
  "use strict";
  const REPORT = JSON.parse(document.getElementById("audit-data").textContent || "{}");
  const metaEl = document.getElementById("packet-meta");
  let META = {};
  try { META = JSON.parse((metaEl && metaEl.textContent) || "{}") || {}; } catch (_) { META = {}; }
  const FINDINGS = Array.isArray(REPORT.findings) ? REPORT.findings : [];
  const RULES = Array.isArray(REPORT.rule_summaries) ? REPORT.rule_summaries : [];
  // Review state is keyed by the receipt SHA-256 (or a content hash) so two different
  // packets never share/overwrite each other's local triage state.
  const STORAGE_KEY = "proof_packet_review_" + (META.storage_key || REPORT.receipt_sha256 || REPORT.audit_id || "default");
  const THEME_KEY = "proof_packet_theme";
  const HC_LABEL = META.hc_label || "High Confidence";
  const NR_LABEL = META.nr_label || "Needs Review";

  let reviewState = {};
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) reviewState = JSON.parse(saved) || {};
  } catch (_) {}

  function saveReview() {
    try { localStorage.setItem(STORAGE_KEY, JSON.stringify(reviewState)); } catch (_) {}
  }

  function getReview(fid) {
    return reviewState[fid] || { status: "PENDING", note: "" };
  }

  function setReview(fid, status, note) {
    const prev = getReview(fid);
    reviewState[fid] = {
      status: status !== undefined ? status : prev.status,
      note: note !== undefined ? note : prev.note
    };
    saveReview();
    updateStagedReadout();
    renderTable();
  }

  // Theme
  const themeBtn = document.getElementById("theme-btn");
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    themeBtn.textContent = theme === "dark" ? "Light" : "Dark";
    try { localStorage.setItem(THEME_KEY, theme); } catch (_) {}
  }
  try {
    const savedTheme = localStorage.getItem(THEME_KEY);
    if (savedTheme === "dark" || savedTheme === "light") applyTheme(savedTheme);
  } catch (_) {}
  themeBtn.addEventListener("click", function() {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // Copy SHA-256 hash (navigator.clipboard is unavailable on file:// in many browsers ->
  // fall back to a hidden textarea + document.execCommand("copy"))
  function copyTextFallback(text) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-1000px";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return !!ok;
    } catch (_) {
      return false;
    }
  }
  function copyText(text, onDone) {
    const finish = function(ok) { if (onDone) onDone(ok); };
    if (navigator.clipboard && navigator.clipboard.writeText && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function() { finish(true); }).catch(function() {
        finish(copyTextFallback(text));
      });
    } else {
      finish(copyTextFallback(text));
    }
  }
  const copyHashEl = document.getElementById("copy-hash");
  if (copyHashEl && REPORT.receipt_sha256) {
    copyHashEl.addEventListener("click", function() {
      const full = REPORT.receipt_sha256;
      const orig = copyHashEl.textContent;
      copyText(full, function(ok) {
        copyHashEl.textContent = ok ? "Copied SHA-256" : "Copy failed - select manually";
        setTimeout(function() { copyHashEl.textContent = orig; }, 1400);
      });
    });
  }

  // State
  let bucketFilter = "ALL";
  let categoryFilter = "ALL";
  let statusFilter = "ALL";
  let searchQuery = "";
  let sortKey = "default";
  let sortDir = 1;
  const openDrawers = new Set();

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtUsd(v) {
    const n = Number(v || 0);
    const abs = Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    return (n < 0 ? "-$" : "$") + abs;
  }

  function fmtPages(pages) {
    if (!Array.isArray(pages) || !pages.length) return "—";
    return pages.length === 1 ? ("p." + pages[0]) : ("pp." + pages.join(","));
  }

  function updateStagedReadout() {
    let cnt = 0;
    let total = 0;
    for (const f of FINDINGS) {
      if (getReview(f.finding_id).status === "APPROVED") {
        cnt += 1;
        total += Number(f.overcharge_usd || 0);
      }
    }
    document.getElementById("staged-readout").innerHTML =
      "Approved: <strong>" + esc(fmtUsd(total)) + "</strong> (" + cnt + ")";
  }

  function buildFilterPills() {
    const host = document.getElementById("filter-pills");
    const hcCount = FINDINGS.filter(f => f.bucket === "HIGH_CONFIDENCE").length;
    const nrCount = FINDINGS.filter(f => f.bucket === "NEEDS_REVIEW").length;
    const catCounts = new Map();
    for (const f of FINDINGS) {
      const c = f.category || "general";
      catCounts.set(c, (catCounts.get(c) || 0) + 1);
    }

    const parts = [];
    parts.push(pillHtml("bucket", "ALL", "All Flagged (" + FINDINGS.length + ")", bucketFilter === "ALL"));
    parts.push(pillHtml("bucket", "HIGH_CONFIDENCE", HC_LABEL + " (" + hcCount + ")", bucketFilter === "HIGH_CONFIDENCE"));
    parts.push(pillHtml("bucket", "NEEDS_REVIEW", NR_LABEL + " (" + nrCount + ")", bucketFilter === "NEEDS_REVIEW"));

    if (catCounts.size > 0) {
      parts.push('<span class="pill-group-sep"></span>');
      for (const [cat, cnt] of Array.from(catCounts.entries()).sort((a, b) => a[0].localeCompare(b[0]))) {
        parts.push(pillHtml("category", cat, cat + " (" + cnt + ")", categoryFilter === cat));
      }
    }

    parts.push('<span class="pill-group-sep"></span>');
    parts.push(pillHtml("status", "ALL", "Any Status", statusFilter === "ALL"));
    parts.push(pillHtml("status", "PENDING", "Pending", statusFilter === "PENDING"));
    parts.push(pillHtml("status", "APPROVED", "Approved", statusFilter === "APPROVED"));
    parts.push(pillHtml("status", "DISMISSED", "Dismissed", statusFilter === "DISMISSED"));

    host.innerHTML = parts.join("");
    host.querySelectorAll("button.pill").forEach(btn => {
      btn.addEventListener("click", function() {
        const kind = btn.getAttribute("data-kind");
        const val = btn.getAttribute("data-val");
        if (kind === "bucket") bucketFilter = val;
        if (kind === "category") categoryFilter = (categoryFilter === val ? "ALL" : val);
        if (kind === "status") statusFilter = val;
        buildFilterPills();
        renderTable();
      });
    });
  }

  function pillHtml(kind, val, label, active) {
    return '<button type="button" class="pill' + (active ? ' active' : '') + '" data-kind="' + esc(kind) + '" data-val="' + esc(val) + '">' + esc(label) + '</button>';
  }

  function matchesSearch(f, q) {
    if (!q) return true;
    const cit = f.citation || {};
    const hay = [
      f.finding_id, f.rule_id, f.rule_title, f.category, f.record_id,
      f.source_table, f.source_file, f.summary, f.formula,
      cit.doc, cit.clause_ref, cit.verified_quote, cit.claimed_quote,
      JSON.stringify(f.raw_record || {})
    ].join(" ").toLowerCase();
    return hay.includes(q);
  }

  function getVisibleFindings() {
    const q = searchQuery.trim().toLowerCase();
    const list = FINDINGS.filter(f => {
      if (bucketFilter !== "ALL" && f.bucket !== bucketFilter) return false;
      if (categoryFilter !== "ALL" && (f.category || "general") !== categoryFilter) return false;
      if (statusFilter !== "ALL" && getReview(f.finding_id).status !== statusFilter) return false;
      return matchesSearch(f, q);
    });

    if (sortKey !== "default") {
      const sevOrder = { high: 0, medium: 1, low: 2 };
      const bktOrder = { HIGH_CONFIDENCE: 0, NEEDS_REVIEW: 1 };
      list.sort((a, b) => {
        let cmp = 0;
        if (sortKey === "overcharge_usd" || sortKey === "confidence") {
          cmp = Number(a[sortKey] || 0) - Number(b[sortKey] || 0);
        } else if (sortKey === "severity") {
          cmp = (sevOrder[a.severity] ?? 9) - (sevOrder[b.severity] ?? 9);
        } else if (sortKey === "bucket") {
          cmp = (bktOrder[a.bucket] ?? 9) - (bktOrder[b.bucket] ?? 9);
        } else {
          cmp = String(a[sortKey] || "").localeCompare(String(b[sortKey] || ""));
        }
        return cmp * sortDir;
      });
    }
    return list;
  }

  function renderDrawerHtml(f) {
    const cit = f.citation || {};
    const rev = getReview(f.finding_id);
    const quoteText = cit.verified_quote || cit.claimed_quote || "(No verbatim quote recorded)";
    const verifiedBadge = cit.verified
      ? '<span class="badge st-approved">VERIFIED ON PDF</span>'
      : '<span class="badge sev-medium">UNVERIFIED (' + esc(cit.verification_status || "unknown") + ')</span>';
    const warnHtml = cit.warning ? '<div class="quote-warn">&#9888; ' + esc(cit.warning) + '</div>' : '';

    const rawEntries = Object.entries(f.raw_record || {});
    const kvHtml = rawEntries.length
      ? rawEntries.map(([k, v]) =>
          '<div class="kv-k">' + esc(k) + '</div><div class="kv-v">' +
          esc(typeof v === "object" && v !== null ? JSON.stringify(v) : String(v)) + '</div>'
        ).join("")
      : '<div class="kv-k">record</div><div class="kv-v">(empty)</div>';

    let s1Html = "";
    if (f.s1_receipt) {
      const r = f.s1_receipt;
      const probsStr = r.probabilities ? " | probs=" + JSON.stringify(r.probabilities) : "";
      const choiceStr = r.choice ? " | choice=" + r.choice : "";
      s1Html =
        '<div class="s1-box">' +
        '<strong>System-1 Receipt:</strong> backend=' + esc(r.backend) +
        ' (' + esc(r.model || r.backend) + ') | P=' + Number(r.probability || 0).toFixed(4) +
        ' [' + esc(r.bucket) + ']' + esc(choiceStr) + esc(probsStr) +
        ' | tokens~' + esc(r.input_tokens_est ?? 0) +
        ' | est=$' + Number(r.est_cost_usd || 0).toFixed(6) +
        '</div>';
    }

    const rowLabel = (f.source_row !== null && f.source_row !== undefined && f.source_row !== "")
      ? (" · row " + f.source_row) : "";

    return (
      '<div class="drawer" data-fid="' + esc(f.finding_id) + '">' +
        '<div class="drawer-header">' +
          '<div class="drawer-title">' + esc(f.finding_id) + ' · ' + esc(f.rule_title || f.rule_id) +
          ' <span style="color:var(--text-muted);font-weight:400;">(' + esc(f.rule_id) + ')</span></div>' +
          '<div class="drawer-controls">' +
            '<input type="text" class="note-input" data-action="note" value="' + esc(rev.note || "") + '" placeholder="Auditor note (optional)...">' +
            '<button type="button" class="btn btn-approve' + (rev.status === "APPROVED" ? " active" : "") + '" data-action="approve">Stage / Approve</button>' +
            '<button type="button" class="btn btn-dismiss' + (rev.status === "DISMISSED" ? " active" : "") + '" data-action="dismiss">Dismiss</button>' +
            (rev.status !== "PENDING" ? '<button type="button" class="btn" data-action="reset">Reset</button>' : '') +
          '</div>' +
        '</div>' +
        '<div class="drawer-grid">' +
          '<div class="proof-card">' +
            '<h4>1. Exact Math / Deterministic Formula</h4>' +
            '<div class="formula-box">' + esc(f.formula || "") + '</div>' +
            '<div><strong>Summary:</strong> ' + esc(f.summary || "") + '</div>' +
          '</div>' +
          '<div class="proof-card">' +
            '<h4>2. Verbatim Document Proof ' + verifiedBadge + '</h4>' +
            '<div class="quote-meta"><strong>Doc:</strong> ' + esc(cit.doc || "—") +
              ' · <strong>Clause:</strong> ' + esc(cit.clause_ref || "—") +
              ' · <strong>Page:</strong> ' + esc(fmtPages(cit.pages)) + '</div>' +
            '<blockquote class="quote-block">' + esc(quoteText) + '</blockquote>' +
            warnHtml +
          '</div>' +
          '<div class="proof-card">' +
            '<h4>3. Raw Source Record &amp; Decision-2 Receipt</h4>' +
            '<div class="raw-meta">source=' + esc(f.source_file || f.source_table || "ledger") +
              ' (table: ' + esc(f.source_table || "—") + ')' + esc(rowLabel) +
              ' · conf=' + (Number(f.confidence || 0) * 100).toFixed(1) + '%</div>' +
            '<div class="kv-grid">' + kvHtml + '</div>' +
            s1Html +
          '</div>' +
        '</div>' +
      '</div>'
    );
  }

  function renderTable() {
    const tbody = document.getElementById("exc-tbody");
    const emptyEl = document.getElementById("empty-state");
    const visible = getVisibleFindings();
    if (!visible.length) {
      tbody.innerHTML = "";
      emptyEl.style.display = "block";
      return;
    }
    emptyEl.style.display = "none";

    const rowsHtml = [];
    for (const f of visible) {
      const fid = f.finding_id;
      const isOpen = openDrawers.has(fid);
      const rev = getReview(fid);
      const cit = f.citation || {};
      const sevClass = f.severity === "high" ? "sev-high" : (f.severity === "low" ? "sev-low" : "sev-medium");
      const bktClass = f.bucket === "HIGH_CONFIDENCE" ? "bkt-hc" : "bkt-nr";
      const bktLabel = f.bucket === "HIGH_CONFIDENCE" ? "HIGH" : "REVIEW";
      const stClass = rev.status === "APPROVED" ? "st-approved" : (rev.status === "DISMISSED" ? "st-dismissed" : "st-pending");
      const citeDot = cit.verified ? '<span class="cite-dot cite-ok" title="Verified against indexed PDF"></span>' : '<span class="cite-dot cite-bad" title="Unverified citation"></span>';
      const clauseLabel = (cit.clause_ref || "—") + " · " + fmtPages(cit.pages);

      rowsHtml.push(
        '<tr class="exc-row' + (isOpen ? " is-open" : "") + (rev.status === "DISMISSED" ? " is-dismissed" : "") + '" data-fid="' + esc(fid) + '" tabindex="0" aria-expanded="' + (isOpen ? "true" : "false") + '">' +
          '<td><span class="caret">&#9654;</span><span class="badge ' + sevClass + '">' + esc(f.severity) + '</span></td>' +
          '<td><span class="badge ' + bktClass + '">' + bktLabel + '</span></td>' +
          '<td>' + esc(f.category || "general") + '</td>' +
          '<td class="mono-id">' + esc(f.record_id) + '</td>' +
          '<td class="num">' + esc(fmtUsd(f.overcharge_usd)) + '</td>' +
          '<td class="num">' + (Number(f.confidence || 0) * 100).toFixed(0) + '%</td>' +
          '<td class="clause-cell">' + citeDot + esc(clauseLabel) + '</td>' +
          '<td class="summary-cell" title="' + esc(f.summary || "") + '">' + esc(f.summary || "") + '</td>' +
          '<td><span class="badge ' + stClass + '">' + esc(rev.status) + '</span></td>' +
        '</tr>'
      );

      if (isOpen) {
        rowsHtml.push('<tr class="drawer-row" data-drawer-for="' + esc(fid) + '"><td colspan="9">' + renderDrawerHtml(f) + '</td></tr>');
      }
    }

    tbody.innerHTML = rowsHtml.join("");

    tbody.querySelectorAll("tr.exc-row").forEach(tr => {
      const toggle = () => {
        const fid = tr.getAttribute("data-fid");
        if (openDrawers.has(fid)) openDrawers.delete(fid);
        else openDrawers.add(fid);
        renderTable();
      };
      tr.addEventListener("click", toggle);
      tr.addEventListener("keydown", ev => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          toggle();
        }
      });
    });

    tbody.querySelectorAll(".drawer").forEach(drawer => {
      const fid = drawer.getAttribute("data-fid");
      const approveBtn = drawer.querySelector('[data-action="approve"]');
      const dismissBtn = drawer.querySelector('[data-action="dismiss"]');
      const resetBtn = drawer.querySelector('[data-action="reset"]');
      const noteInput = drawer.querySelector('[data-action="note"]');

      if (approveBtn) approveBtn.addEventListener("click", e => { e.stopPropagation(); setReview(fid, "APPROVED"); });
      if (dismissBtn) dismissBtn.addEventListener("click", e => { e.stopPropagation(); setReview(fid, "DISMISSED"); });
      if (resetBtn) resetBtn.addEventListener("click", e => { e.stopPropagation(); setReview(fid, "PENDING"); });
      if (noteInput) {
        noteInput.addEventListener("click", e => e.stopPropagation());
        noteInput.addEventListener("change", e => {
          const cur = getReview(fid);
          reviewState[fid] = { status: cur.status, note: e.target.value };
          saveReview();
        });
      }
    });
  }

  function renderRulesFooter() {
    const tbody = document.getElementById("rules-tbody");
    const sumEl = document.getElementById("rules-summary");
    sumEl.textContent = "Rule Execution & Citation Verification Audit Trail (" + RULES.length + " rules)";
    tbody.innerHTML = RULES.map(r => {
      const exp = Number(r.high_confidence_exposure_usd || 0) + Number(r.needs_review_exposure_usd || 0);
      const citeCell = r.citation_verified
        ? '<span class="badge st-approved">VERIFIED</span>'
        : '<span class="badge sev-medium" title="' + esc(r.citation_warning || "") + '">' + esc(r.citation_status) + '</span>';
      const errNote = r.error ? ' <span class="badge sev-high" title="' + esc(r.error) + '">ERROR</span>' : '';
      return (
        '<tr>' +
          '<td class="mono-id">' + esc(r.rule_id) + errNote + '</td>' +
          '<td>' + esc(r.check_type) + '</td>' +
          '<td>' + esc(r.title) + '</td>' +
          '<td class="num">' + Number(r.rows_scanned || 0).toLocaleString() + '</td>' +
          '<td class="num">' + Number(r.high_confidence_count || 0) + '</td>' +
          '<td class="num">' + Number(r.needs_review_count || 0) + '</td>' +
          '<td class="num">' + Number(r.clean_count || 0).toLocaleString() + '</td>' +
          '<td class="num">' + esc(fmtUsd(exp)) + '</td>' +
          '<td>' + citeCell + '</td>' +
          '<td class="num">' + Number(r.runtime_ms || 0).toFixed(1) + 'ms</td>' +
        '</tr>'
      );
    }).join("");
  }

  // Sorting
  document.querySelectorAll(".exc-table thead th.sortable").forEach(th => {
    th.addEventListener("click", function() {
      const k = th.getAttribute("data-sort");
      if (sortKey === k) sortDir *= -1;
      else { sortKey = k; sortDir = (k === "overcharge_usd" || k === "confidence") ? -1 : 1; }
      renderTable();
    });
  });

  // Search
  document.getElementById("search-input").addEventListener("input", function(e) {
    searchQuery = e.target.value || "";
    renderTable();
  });

  // Export Reviewed CSV
  // csvSafe(): neutralize spreadsheet formula injection (CWE-1236) on untrusted text cells
  // by prefixing a single quote when a value (or its first non-space char) starts with
  // = + - @ TAB CR or their fullwidth variants.
  const CSV_FORMULA_RE = /^[=+\-@\t\r\uFF1D\uFF0B\uFF0D\uFF20]/;
  function csvSafe(v) {
    const s = String(v == null ? "" : v);
    if (!s) return "";
    if (CSV_FORMULA_RE.test(s) || CSV_FORMULA_RE.test(s.replace(/^ +/, ""))) return "'" + s;
    return s;
  }
  function csvCell(v) {
    const s = String(v == null ? "" : v);
    return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  document.getElementById("export-csv-btn").addEventListener("click", function() {
    const cols = [
      "finding_id", "review_status", "reviewer_note", "severity", "bucket", "category",
      "rule_id", "record_id", "source_file", "source_row", "exposure_usd", "confidence",
      "clause_ref", "doc_name", "pdf_pages", "citation_verified", "verbatim_quote",
      "formula", "summary", "receipt_sha256"
    ];
    const lines = [cols.map(csvCell).join(",")];
    for (const f of FINDINGS) {
      const rev = getReview(f.finding_id);
      const cit = f.citation || {};
      lines.push([
        csvSafe(f.finding_id),
        csvSafe(rev.status),
        csvSafe(rev.note || ""),
        csvSafe(f.severity),
        csvSafe(f.bucket),
        csvSafe(f.category),
        csvSafe(f.rule_id),
        csvSafe(f.record_id),
        csvSafe(f.source_file || f.source_table || ""),
        f.source_row == null ? "" : csvSafe(f.source_row),
        Number(f.overcharge_usd || 0).toFixed(2),
        Number(f.confidence || 0).toFixed(4),
        csvSafe(cit.clause_ref || ""),
        csvSafe(cit.doc || ""),
        csvSafe(Array.isArray(cit.pages) ? cit.pages.join(",") : ""),
        cit.verified ? "true" : "false",
        csvSafe(cit.verified_quote || cit.claimed_quote || ""),
        csvSafe(f.formula || ""),
        csvSafe(f.summary || ""),
        csvSafe(REPORT.receipt_sha256 || "")
      ].map(csvCell).join(","));
    }
    const blob = new Blob([lines.join("\r\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = (REPORT.rulebook_id || "audit") + "_reviewed.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  // 1-Click GC / Vendor Dispute Memo Export
  const disputeBtn = document.getElementById("export-dispute-btn");
  if (disputeBtn) {
    disputeBtn.addEventListener("click", function() {
      const approved = FINDINGS.filter(f => getReview(f.finding_id).status === "approved");
      const active = approved.length
        ? approved
        : FINDINGS.filter(f => getReview(f.finding_id).status !== "dismissed" && f.bucket === "HIGH_CONFIDENCE");
      const totalDed = active.reduce((acc, f) => acc + Number(f.overcharge_usd || 0), 0);
      const today = new Date().toISOString().slice(0, 10);
      const lines = [
        "PAYMENT APPLICATION / BILLING DISPUTE NOTICE",
        "Date: " + today,
        "Audit Reference: " + (REPORT.title || REPORT.rulebook_id || "Contract Compliance Audit"),
        "Verification Receipt: sha256:" + (REPORT.receipt_sha256 || "n/a"),
        "Total Disputed / Deducted Amount: " + fmtUsd(totalDed) + " across " + active.length + " item(s)",
        "",
        "Dear Contractor / Vendor,",
        "",
        "During our contract compliance and pay application review, the following " + active.length + " line item(s) could not be certified for payment as submitted. Please revise and resubmit with supporting documentation or credit adjustments:",
        ""
      ];
      active.forEach((f, idx) => {
        const cit = f.citation || {};
        const rev = getReview(f.finding_id);
        const pages = Array.isArray(cit.pages) && cit.pages.length ? ("p." + cit.pages.join(",")) : "";
        const quote = cit.verified_quote || cit.claimed_quote || "";
        lines.push((idx + 1) + ". [" + (f.record_id || f.finding_id) + "] " + fmtUsd(f.overcharge_usd) + " — " + (f.summary || f.category));
        if (f.formula) lines.push("   Calculation: " + f.formula);
        if (cit.clause_ref || cit.doc || pages) {
          lines.push("   Contract Authority: " + [cit.clause_ref, cit.doc, pages].filter(Boolean).join(" | "));
        }
        if (quote) lines.push('   Verbatim Quote: "' + quote + '"');
        if (rev.note) lines.push("   Reviewer Note: " + rev.note);
        lines.push("");
      });
      if (!active.length) {
        lines.push("No open disputed exceptions selected.");
      }
      lines.push("Please confirm revised billing totals prior to disbursement.");
      const blob = new Blob([lines.join("\r\n")], { type: "text/plain;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = (REPORT.rulebook_id || "audit") + "_dispute_memo.txt";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  buildFilterPills();
  updateStagedReadout();
  renderTable();
  renderRulesFooter();
})();
"""
_INLINE_JS_SHA256_B64 = base64.b64encode(hashlib.sha256(_INLINE_JS.encode("utf-8")).digest()).decode("ascii")


def _build_html(report: dict[str, Any]) -> str:
    title = html.escape(str(report.get("title") or report.get("rulebook_id") or "Audit Proof Packet"))
    domain = html.escape(str(report.get("domain") or "general"))
    hc_usd = _fmt_usd(report.get("total_high_confidence_exposure_usd"))
    nr_count = _safe_int(report.get("needs_review_count"))
    nr_usd = _fmt_usd(report.get("total_needs_review_exposure_usd"))
    hc_count = _safe_int(report.get("high_confidence_count"))
    scanned = f"{_safe_int(report.get('records_scanned')):,}"
    clean_count = f"{_safe_int(report.get('clean_count')):,}"
    runtime_str = _fmt_runtime(report.get("runtime_ms"))
    cost_str = _fmt_cost(report.get("s1_estimated_cost_usd"))
    backend_str = html.escape(str(report.get("s1_backend") or "deterministic"))
    receipt_full = str(report.get("receipt_sha256") or "")
    receipt_short = html.escape(receipt_full[:12] if receipt_full else "n/a")
    unverified_cnt = _safe_int(report.get("unverified_citations_count"))
    failed_cnt = _failed_rules_count(report)

    unverified_badge = ""
    if unverified_cnt > 0:
        unverified_badge = (
            f'<span class="hdr-sep">·</span>'
            f'<span class="pill-warn" title="One or more rule citations failed PDF page verification">'
            f'&#9888; {unverified_cnt} Unverified Citation{"s" if unverified_cnt != 1 else ""}</span>'
        )

    error_badge = ""
    error_banner = ""
    if failed_cnt > 0:
        errored = [
            r for r in (report.get("rule_summaries") or []) if isinstance(r, dict) and r.get("error")
        ]
        error_badge = (
            f'<span class="hdr-sep">·</span>'
            f'<span class="pill-error" id="rules-errored-badge" title="One or more rules failed to execute; '
            f'totals below are INCOMPLETE">&#10006; {failed_cnt} RULE(S) ERRORED</span>'
        )
        items = "".join(
            f"<li><code>{html.escape(str(r.get('rule_id') or '?'))}</code>: "
            f"{html.escape(str(r.get('error'))[:500])}</li>"
            for r in errored[:25]
        )
        error_banner = (
            f'<div class="error-banner" id="rules-error-banner" role="alert">'
            f"<strong>&#10006; {failed_cnt} RULE(S) ERRORED — this audit is INCOMPLETE.</strong> "
            f"Exposure totals exclude rules that failed to run."
            + (f"<ul>{items}</ul>" if items else "")
            + "</div>"
        )

    embedded_json = _safe_json_for_script(report)
    hc_label, nr_label = _threshold_labels(report)
    meta_json = _safe_json_for_script(
        {
            "storage_key": _report_storage_key(report),
            "hc_label": hc_label,
            "nr_label": nr_label,
            "failed_rules_count": failed_cnt,
        }
    )
    csp = (
        "default-src 'none'; "
        f"script-src 'sha256-{_INLINE_JS_SHA256_B64}'; "
        "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
    )

    # Pre-render static noscript / initial rows summary for inspection even without JS execution
    findings = report.get("findings") or []
    noscript_rows: list[str] = []
    for f in findings:
        if not isinstance(f, dict):
            continue
        cit = f.get("citation") or {}
        clause = html.escape(str(cit.get("clause_ref") or "—"))
        pgs = html.escape(_fmt_pages(cit.get("pages")))
        noscript_rows.append(
            f"<tr>"
            f"<td>{html.escape(str(f.get('severity', '')))}</td>"
            f"<td>{html.escape(str(f.get('bucket', '')))}</td>"
            f"<td>{html.escape(str(f.get('category', '')))}</td>"
            f"<td>{html.escape(str(f.get('record_id', '')))}</td>"
            f"<td>{html.escape(_fmt_usd(f.get('overcharge_usd')))}</td>"
            f"<td>{_safe_float(f.get('confidence')) * 100:.0f}%</td>"
            f"<td>{clause} ({pgs})</td>"
            f"<td>{html.escape(str(f.get('summary', '')))}</td>"
            f"</tr>"
        )
    noscript_html = (
        "<noscript><div class='noscript-note'>JavaScript is disabled. Showing static exception table:</div>"
        "<table class='exc-table'><thead><tr>"
        "<th>Severity</th><th>Bucket</th><th>Category</th><th>Record</th>"
        "<th>Exposure $</th><th>Conf</th><th>Clause &amp; Page</th><th>Summary</th>"
        "</tr></thead><tbody>"
        + "".join(noscript_rows)
        + "</tbody></table></noscript>"
    )

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} — Audit Proof Packet</title>
<style>
:root {{
  --bg: #f8f9fb;
  --surface: #ffffff;
  --surface-alt: #f2f4f7;
  --drawer-bg: #fbfcfd;
  --border: #d8dee6;
  --border-strong: #b8c2cf;
  --text: #111827;
  --text-muted: #4b5563;
  --text-faint: #6b7280;
  --accent: #0f4c81;
  --accent-soft: #e6f0f9;
  --high-bg: #fee2e2;
  --high-fg: #991b1b;
  --med-bg: #fef3c7;
  --med-fg: #92400e;
  --low-bg: #e5e7eb;
  --low-fg: #374151;
  --ok-bg: #dcfce7;
  --ok-fg: #166534;
  --warn-bg: #ffedd5;
  --warn-fg: #9a3412;
  --row-hover: #f3f6fa;
  --row-open: #eef4fa;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, "Helvetica Neue", Arial, sans-serif;
}}
[data-theme="dark"] {{
  --bg: #0d1117;
  --surface: #161b22;
  --surface-alt: #1c222b;
  --drawer-bg: #11161d;
  --border: #30363d;
  --border-strong: #484f58;
  --text: #e6edf3;
  --text-muted: #9da7b3;
  --text-faint: #7d8590;
  --accent: #58a6ff;
  --accent-soft: #17283d;
  --high-bg: #3d1417;
  --high-fg: #ff8b8b;
  --med-bg: #3b2a0c;
  --med-fg: #f5c26b;
  --low-bg: #262c36;
  --low-fg: #adbac7;
  --ok-bg: #123321;
  --ok-fg: #6ee7a0;
  --warn-bg: #3e2210;
  --warn-fg: #fdba74;
  --row-hover: #1b222c;
  --row-open: #162231;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 13px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 30;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 10px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 14px;
}}
.hdr-line {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 8px;
  font-size: 13px;
}}
.hdr-title {{
  font-weight: 700;
  font-size: 14px;
  letter-spacing: -0.01em;
}}
.hdr-domain {{
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 1px 6px;
  border-radius: 3px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  color: var(--text-muted);
}}
.hdr-sep {{ color: var(--border-strong); user-select: none; }}
.hdr-metric {{ color: var(--text-muted); }}
.hdr-metric strong {{
  color: var(--text);
  font-variant-numeric: tabular-nums;
}}
.hdr-exposure strong {{ color: var(--high-fg); }}
.hdr-hash {{
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text-muted);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  padding: 2px 6px;
  border-radius: 4px;
  cursor: pointer;
}}
.hdr-hash:hover {{ border-color: var(--accent); color: var(--text); }}
.pill-warn {{
  font-size: 11.5px;
  font-weight: 600;
  padding: 2px 7px;
  border-radius: 4px;
  background: var(--warn-bg);
  color: var(--warn-fg);
}}
.hdr-actions {{
  display: flex;
  align-items: center;
  gap: 8px;
}}
.staged-readout {{
  font-size: 12px;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
  padding: 3px 8px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 4px;
}}
.staged-readout strong {{ color: var(--ok-fg); }}
.btn {{
  font-family: var(--sans);
  font-size: 12px;
  font-weight: 600;
  padding: 5px 10px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--surface);
  color: var(--text);
  cursor: pointer;
  white-space: nowrap;
}}
.btn:hover {{ background: var(--surface-alt); }}
.btn-primary {{
  background: var(--accent);
  border-color: var(--accent);
  color: #ffffff;
}}
.btn-primary:hover {{ opacity: 0.92; background: var(--accent); }}
.btn-approve {{
  border-color: var(--ok-fg);
  color: var(--ok-fg);
  background: transparent;
}}
.btn-approve.active, .btn-approve:hover {{
  background: var(--ok-bg);
}}
.btn-dismiss {{
  border-color: var(--border-strong);
  color: var(--text-muted);
  background: transparent;
}}
.btn-dismiss.active, .btn-dismiss:hover {{
  background: var(--low-bg);
  color: var(--text);
}}
.toolbar {{
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 8px 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}}
.pills {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}}
.pill-group-sep {{
  width: 1px;
  height: 18px;
  background: var(--border);
  margin: 0 4px;
}}
.pill {{
  font-family: var(--sans);
  font-size: 12px;
  padding: 3px 9px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text-muted);
  cursor: pointer;
  font-variant-numeric: tabular-nums;
}}
.pill:hover {{ border-color: var(--border-strong); color: var(--text); }}
.pill.active {{
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent);
  font-weight: 600;
}}
.search-wrap {{
  display: flex;
  align-items: center;
  gap: 6px;
}}
.search-input {{
  font-family: var(--sans);
  font-size: 12.5px;
  padding: 5px 10px;
  width: 260px;
  max-width: 100%;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  background: var(--bg);
  color: var(--text);
}}
.search-input:focus {{
  outline: 2px solid var(--accent-soft);
  border-color: var(--accent);
}}
.main-wrap {{
  padding: 12px 16px 28px;
}}
.table-shell {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow-x: auto;
}}
table.exc-table {{
  width: 100%;
  border-collapse: collapse;
  table-layout: auto;
}}
.exc-table thead th {{
  text-align: left;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--text-muted);
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  padding: 7px 10px;
  white-space: nowrap;
  user-select: none;
}}
.exc-table thead th.sortable {{ cursor: pointer; }}
.exc-table thead th.sortable:hover {{ color: var(--text); }}
.exc-table thead th.num, .exc-table td.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
  font-family: var(--mono);
  white-space: nowrap;
}}
tr.exc-row {{
  border-bottom: 1px solid var(--border);
  cursor: pointer;
  transition: background 0.08s ease;
}}
tr.exc-row:hover {{ background: var(--row-hover); }}
tr.exc-row.is-open {{ background: var(--row-open); }}
tr.exc-row.is-dismissed {{ opacity: 0.52; }}
tr.exc-row td {{
  padding: 7px 10px;
  vertical-align: middle;
}}
.caret {{
  display: inline-block;
  width: 12px;
  color: var(--text-faint);
  font-size: 10px;
  transition: transform 0.12s ease;
}}
tr.exc-row.is-open .caret {{ transform: rotate(90deg); color: var(--accent); }}
.badge {{
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 3px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  white-space: nowrap;
}}
.sev-high {{ background: var(--high-bg); color: var(--high-fg); }}
.sev-medium {{ background: var(--med-bg); color: var(--med-fg); }}
.sev-low {{ background: var(--low-bg); color: var(--low-fg); }}
.bkt-hc {{ background: var(--high-bg); color: var(--high-fg); }}
.bkt-nr {{ background: var(--med-bg); color: var(--med-fg); }}
.st-approved {{ background: var(--ok-bg); color: var(--ok-fg); }}
.st-dismissed {{ background: var(--low-bg); color: var(--low-fg); }}
.st-pending {{ background: transparent; border: 1px solid var(--border); color: var(--text-faint); }}
.mono-id {{ font-family: var(--mono); font-size: 12px; font-weight: 600; }}
.clause-cell {{ white-space: nowrap; font-size: 12px; }}
.cite-dot {{
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: middle;
}}
.cite-ok {{ background: #16a34a; }}
.cite-bad {{ background: #d97706; }}
.summary-cell {{
  max-width: 520px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}}
tr.drawer-row td {{
  padding: 0;
  background: var(--drawer-bg);
  border-bottom: 2px solid var(--border-strong);
}}
.drawer {{
  padding: 14px 16px 16px 26px;
}}
.drawer-header {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--border);
}}
.drawer-title {{
  font-weight: 700;
  font-size: 13.5px;
}}
.drawer-controls {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}}
.note-input {{
  font-family: var(--sans);
  font-size: 12px;
  padding: 4px 8px;
  width: 220px;
  border: 1px solid var(--border);
  border-radius: 4px;
  background: var(--surface);
  color: var(--text);
}}
.drawer-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
}}
@media (max-width: 1080px) {{
  .drawer-grid {{ grid-template-columns: 1fr; }}
}}
.proof-card {{
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 10px 12px;
  min-width: 0;
}}
.proof-card h4 {{
  margin: 0 0 8px 0;
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-muted);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}}
.formula-box {{
  font-family: var(--mono);
  font-size: 12px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 8px 10px;
  white-space: pre-wrap;
  word-break: break-word;
  margin-bottom: 8px;
}}
.quote-meta {{
  font-size: 12px;
  color: var(--text-muted);
  margin-bottom: 6px;
}}
.quote-block {{
  margin: 0;
  padding: 8px 10px;
  border-left: 3px solid var(--accent);
  background: var(--surface-alt);
  font-family: Georgia, "Times New Roman", serif;
  font-size: 12.5px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
}}
.quote-warn {{
  margin-top: 6px;
  padding: 6px 8px;
  border-radius: 4px;
  background: var(--warn-bg);
  color: var(--warn-fg);
  font-size: 11.5px;
  font-weight: 600;
}}
.raw-meta {{
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text-muted);
  margin-bottom: 6px;
}}
.kv-grid {{
  display: grid;
  grid-template-columns: minmax(90px, auto) 1fr;
  gap: 3px 10px;
  font-size: 12px;
  max-height: 210px;
  overflow-y: auto;
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 6px 8px;
  background: var(--surface-alt);
}}
.kv-k {{
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text-muted);
  word-break: break-word;
}}
.kv-v {{
  font-family: var(--mono);
  font-size: 11.5px;
  color: var(--text);
  word-break: break-word;
}}
.s1-box {{
  margin-top: 8px;
  padding: 7px 9px;
  border-radius: 4px;
  border: 1px solid var(--border);
  background: var(--accent-soft);
  font-size: 11.5px;
  font-family: var(--mono);
}}
.empty-state {{
  padding: 28px 16px;
  text-align: center;
  color: var(--text-muted);
}}
details.rules-footer {{
  margin-top: 14px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px 12px;
}}
details.rules-footer summary {{
  cursor: pointer;
  font-weight: 600;
  font-size: 12px;
  color: var(--text-muted);
}}
.rules-table {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 8px;
  font-size: 12px;
}}
.rules-table th, .rules-table td {{
  padding: 5px 8px;
  border-bottom: 1px solid var(--border);
  text-align: left;
}}
.rules-table th.num, .rules-table td.num {{
  text-align: right;
  font-family: var(--mono);
  font-variant-numeric: tabular-nums;
}}
.noscript-note {{ padding: 10px; color: var(--warn-fg); background: var(--warn-bg); margin-bottom: 8px; }}
.pill-error {{
  font-size: 11.5px;
  font-weight: 800;
  padding: 2px 8px;
  border-radius: 4px;
  background: #b91c1c;
  color: #ffffff;
  letter-spacing: 0.02em;
}}
.error-banner {{
  margin: 0;
  padding: 10px 16px;
  background: #b91c1c;
  color: #ffffff;
  font-size: 13px;
  border-bottom: 2px solid #7f1d1d;
}}
.error-banner ul {{ margin: 6px 0 0 18px; padding: 0; font-size: 12px; }}
.error-banner code {{ font-family: var(--mono); background: rgba(0,0,0,0.25); padding: 0 4px; border-radius: 3px; }}
.local-note {{
  margin-top: 10px;
  font-size: 11.5px;
  color: var(--text-faint);
}}
</style>
</head>
<body>

<header class="topbar">
  <div class="hdr-line">
    <span class="hdr-title">{title}</span>
    <span class="hdr-domain">{domain}</span>
    <span class="hdr-sep">·</span>
    <span class="hdr-metric hdr-exposure">High-Confidence Exposure: <strong>{hc_usd}</strong> ({hc_count})</span>
    <span class="hdr-sep">·</span>
    <span class="hdr-metric">Needs Review: <strong>{nr_count}</strong> ({nr_usd})</span>
    <span class="hdr-sep">·</span>
    <span class="hdr-metric">Scanned: <strong>{scanned}</strong> ({clean_count} clean)</span>
    <span class="hdr-sep">·</span>
    <span class="hdr-metric">{runtime_str} · {backend_str} ({cost_str})</span>
    <span class="hdr-sep">·</span>
    <span class="hdr-hash" id="copy-hash" title="Click to copy full SHA-256 verification hash: {html.escape(receipt_full)}">sha256:{receipt_short}</span>
    {unverified_badge}
    {error_badge}
  </div>
  <div class="hdr-actions">
    <span class="staged-readout" id="staged-readout">Approved: <strong>$0.00</strong> (0)</span>
    <button class="btn" id="export-dispute-btn" type="button" title="Download ready-to-send Contractor/Vendor Dispute Memo">Dispute Memo</button>
    <button class="btn btn-primary" id="export-csv-btn" type="button">Export Reviewed CSV</button>
    <button class="btn" id="theme-btn" type="button" title="Toggle Dark/Light Theme">Dark</button>
  </div>
</header>
{error_banner}

<section class="toolbar">
  <div class="pills" id="filter-pills"></div>
  <div class="search-wrap">
    <input class="search-input" id="search-input" type="search" placeholder="Filter record, clause, quote, vendor..." aria-label="Search exceptions">
  </div>
</section>

<main class="main-wrap">
  {noscript_html}
  <div class="table-shell">
    <table class="exc-table" id="exc-table">
      <thead>
        <tr>
          <th class="sortable" data-sort="severity">Severity</th>
          <th class="sortable" data-sort="bucket">Bucket</th>
          <th class="sortable" data-sort="category">Category</th>
          <th class="sortable" data-sort="record_id">Record</th>
          <th class="sortable num" data-sort="overcharge_usd">Exposure $</th>
          <th class="sortable num" data-sort="confidence">Conf</th>
          <th>Clause &amp; Page</th>
          <th>Summary</th>
          <th>Status</th>
        </tr>
      </thead>
      <tbody id="exc-tbody"></tbody>
    </table>
    <div class="empty-state" id="empty-state" style="display:none;">No exceptions match the current filters.</div>
  </div>

  <details class="rules-footer" id="rules-footer">
    <summary id="rules-summary">Rule Execution &amp; Citation Verification Audit Trail</summary>
    <table class="rules-table">
      <thead>
        <tr>
          <th>Rule ID</th>
          <th>Type</th>
          <th>Title</th>
          <th class="num">Scanned</th>
          <th class="num">High Conf</th>
          <th class="num">Review</th>
          <th class="num">Clean</th>
          <th class="num">Exposure $</th>
          <th>Citation</th>
          <th class="num">Runtime</th>
        </tr>
      </thead>
      <tbody id="rules-tbody"></tbody>
    </table>
  </details>
  <p class="local-note" id="local-review-note">Note: review decisions (Stage / Approve, Dismiss, notes) are saved only in this browser's local storage for this packet; they are not written back to the audit files. Use "Export Reviewed CSV" to keep them.</p>
</main>

<script type="application/json" id="audit-data">{embedded_json}</script>
<script type="application/json" id="packet-meta">{meta_json}</script>
<script>{_INLINE_JS}</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------


def render_proof_packet(
    audit_report: AuditReport | dict[str, Any],
    output_dir: str | Path,
) -> dict[str, str]:
    """Render clickable offline `proof_packet.html`, `audit_export.csv`, and `audit_report.json`.

    Returns:
        Dict with keys `"html"`, `"csv"`, and `"json"` mapping to output file paths.
    """
    report_dict = _as_report_dict(audit_report)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    html_path = out / "proof_packet.html"
    csv_path = out / "audit_export.csv"
    json_path = out / "audit_report.json"

    atomic_write_text(html_path, _build_html(report_dict))
    _write_csv(report_dict, csv_path)
    atomic_write_text(
        json_path,
        json.dumps(report_dict, indent=2, ensure_ascii=False, default=str) + "\n",
    )

    return {
        "html": str(html_path),
        "csv": str(csv_path),
        "json": str(json_path),
    }
