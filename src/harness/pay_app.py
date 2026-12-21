"""AIA G702 / G703 Construction Pay Application Parser & Code-Mode Audit Synthesizer.

Zero-dependency (stdlib + optional `pdftotext -layout`) parser for real-world construction
draw packets:
1. Detects & extracts AIA G702 (Application & Certification for Payment) cover sheets from
   PDFs/text into a normalized `pay_app_summary` SQLite table.
2. Detects & extracts AIA G703 (Continuation Sheet / Schedule of Values) line-item grids
   from PDFs (`pdftotext -layout` or raw text) into a normalized `pay_app_sov` SQLite table.
3. Also recognizes messy Excel/CSV Schedule of Values tables ingested by `ingest.py`.
4. Synthesizes deterministic read-only SQLite Code Mode audit rules anchored to the
   O(log N) Contract Blackboard (horizontal SOV math, >100% over-billing, balance math,
   G702 cover roll-ups, G702-vs-G703 cross-footing, Draw-over-Draw prior-billed tamper
   detection, and contract-grounded retainage shortfall checks).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
from typing import Any


# ---------------------------------------------------------------------------
# Number & Header Parsing Helpers
# ---------------------------------------------------------------------------

_MONEY_TOKEN_RE = re.compile(
    r"(?:\(\s*\$?\s*\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?\s*\)|"
    r"-?\$?\s*\d{1,3}(?:,\d{3})*(?:\.\d{2})|"
    r"-?\$\s*\d+(?:\.\d{1,2})?|"
    r"\b\d{1,3}(?:\.\d{1,2})?%|"
    r"(?:^|(?<=\s))-(?=\s|$))"
)

_G702_CUES = (
    "application and certification for payment",
    "application and certificate for payment",
    "aia document g702",
    "original contract sum",
    "contract sum to date",
    "current payment due",
    "less previous certificates",
)

_G703_CUES = (
    "continuation sheet",
    "aia document g703",
    "schedule of values",
    "from previous application",
    "materials presently stored",
    "total completed and stored",
    "balance to finish",
)

_SKIP_SOV_LABELS = (
    "grand total",
    "total",
    "subtotal",
    "sub-total",
    "page total",
    "continued",
    "item no",
    "description of work",
)


def _parse_money(tok: str | None) -> float | None:
    if tok is None:
        return None
    s = str(tok).strip()
    if not s or s in ("-", "—", "–", "$ -", "$-", "$0", "$ 0"):
        return 0.0
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = s.replace("$", "").replace(",", "").replace("%", "").strip()
    if not s or s == "-":
        return 0.0
    try:
        val = float(s)
        return -val if neg else val
    except ValueError:
        return None


def _is_g702_page(text: str) -> bool:
    low = " ".join((text or "").lower().split())
    hits = sum(1 for cue in _G702_CUES if cue in low)
    return hits >= 2


def _is_g703_page(text: str) -> bool:
    low = " ".join((text or "").lower().split())
    hits = sum(1 for cue in _G703_CUES if cue in low)
    return hits >= 2


def _extract_app_no(text: str, filename: str = "") -> int | None:
    for src in (text or "", filename or ""):
        m = re.search(
            r"\b(?:application\s*(?:no\.?|number|#)|pay\s*app(?:lication)?\s*(?:no\.?|#)?|draw\s*(?:no\.?|#)?)\s*[:#-]?\s*0*(\d{1,4})\b",
            src,
            re.IGNORECASE,
        )
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def _extract_period_to(text: str) -> str | None:
    m = re.search(
        r"\bperiod\s*to\s*[:#-]?\s*([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})",
        text or "",
        re.IGNORECASE,
    )
    return m.group(1).strip() if m else None


def _run_pdftotext_layout(pdf_path: Path, env: dict[str, str] | None = None) -> list[str] | None:
    """Run `pdftotext -layout` on a pay-app PDF so multi-column G703 grids stay aligned."""
    pdftotext = shutil.which("pdftotext")
    if not pdftotext or not pdf_path.is_file():
        return None
    try:
        proc = subprocess.run(
            [pdftotext, "-layout", str(pdf_path.resolve()), "-"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=60,
            check=False,
            env=env,
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        pages = proc.stdout.split("\f")
        if len(pages) > 1 and pages[-1].strip() == "":
            pages = pages[:-1]
        return pages
    except (OSError, subprocess.SubprocessError):
        return None


# ---------------------------------------------------------------------------
# G702 Cover Sheet Extraction
# ---------------------------------------------------------------------------

_G702_LINE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("original_contract_sum", re.compile(r"original\s+contract\s+sum[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("net_change_by_change_orders", re.compile(r"net\s+change\s+by\s+change\s+orders?[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("contract_sum_to_date", re.compile(r"contract\s+sum\s+to\s+date[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("total_completed_and_stored", re.compile(r"total\s+completed\s*(?:&|and)\s*stored\s+to\s+date[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("retainage_total", re.compile(r"total\s+retainage[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("total_earned_less_retainage", re.compile(r"total\s+earned\s+less\s+retainage[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("less_previous_certificates", re.compile(r"less\s+previous\s+certificates?\s+for\s+payment[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("current_payment_due", re.compile(r"current\s+payment\s+due[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
    ("balance_to_finish_plus_retainage", re.compile(r"balance\s+to\s+finish(?:,?\s*including\s+retainage)?[^\n]*?(\(?-?\$?\s*\d[\d,]*\.\d{2}\)?)\s*$", re.IGNORECASE | re.MULTILINE)),
]


def parse_g702_cover_page(text: str, source_file: str, page_number: int) -> dict[str, Any] | None:
    if not _is_g702_page(text):
        return None
    row: dict[str, Any] = {
        "pay_app_id": None,
        "application_no": _extract_app_no(text, source_file),
        "period_to": _extract_period_to(text),
        "original_contract_sum": None,
        "net_change_by_change_orders": None,
        "contract_sum_to_date": None,
        "total_completed_and_stored": None,
        "retainage_total": None,
        "total_earned_less_retainage": None,
        "less_previous_certificates": None,
        "current_payment_due": None,
        "balance_to_finish_plus_retainage": None,
        "_source_file": source_file,
        "_source_row": int(page_number),
    }
    found = 0
    for field_name, pat in _G702_LINE_PATTERNS:
        m = pat.search(text)
        if m:
            val = _parse_money(m.group(1))
            if val is not None:
                row[field_name] = round(val, 2)
                found += 1
    # Fallback for "5. RETAINAGE: ... $X" when "Total Retainage" wording isn't used
    if row["retainage_total"] is None:
        m_ret = re.search(
            r"(?:^|\n)\s*5\.?\s*retainage[^\n$0-9]{0,40}(\$?\s*\d[\d,]*\.\d{2})",
            text,
            re.IGNORECASE,
        )
        if m_ret:
            val = _parse_money(m_ret.group(1))
            if val is not None:
                row["retainage_total"] = round(val, 2)
                found += 1
    if found < 3:
        return None
    app_label = f"PA-{row['application_no']:03d}" if row["application_no"] is not None else f"PA-P{page_number}"
    row["pay_app_id"] = f"{Path(source_file).stem}:{app_label}"
    return row


# ---------------------------------------------------------------------------
# G703 Schedule of Values (Continuation Sheet) Extraction
# ---------------------------------------------------------------------------

_ROW_ITEM_PREFIX_RE = re.compile(r"^\s*([A-Za-z]{0,3}\d{1,5}(?:[.-]\d{1,4})?)\s+(.+)$")


def _parse_g703_row_line(line: str, application_no: int | None, source_file: str, page_number: int) -> dict[str, Any] | None:
    s = line.strip()
    if len(s) < 12:
        return None
    m_pref = _ROW_ITEM_PREFIX_RE.match(s)
    if not m_pref:
        return None
    item_no = m_pref.group(1).strip()
    rest = m_pref.group(2).strip()

    # Extract trailing numeric columns (typically 6 to 8 columns: C, D, E, F, G, %, H, [I])
    tokens = list(_MONEY_TOKEN_RE.finditer(rest))
    if len(tokens) < 5:
        return None

    # Take the rightmost contiguous cluster of 6..8 numeric columns
    tail = tokens[-8:] if len(tokens) >= 8 else tokens
    # Separate description (everything before the first numeric column in the cluster)
    first_num_start = tail[0].start()
    desc = rest[:first_num_start].strip(" \t|-:")
    if not desc or len(desc) < 2:
        return None
    desc_low = desc.lower()
    if any(desc_low == lbl or desc_low.startswith(lbl + " ") for lbl in _SKIP_SOV_LABELS):
        return None

    # Parse numeric tokens while tracking which token is percentage (`%`)
    parsed: list[tuple[float, bool]] = []
    for t in tail:
        raw_t = t.group(0).strip()
        is_pct = raw_t.endswith("%")
        val = _parse_money(raw_t)
        if val is None:
            return None
        parsed.append((val, is_pct))

    # Map standard AIA G703 columns:
    # 8 cols: C(sched), D(prev), E(this), F(stored), G(total), Pct(G/C), H(bal), I(retainage)
    # 7 cols: C, D, E, F, G, Pct, H  (no retainage col) OR C, D, E, F, G, H, I (no % col)
    # 6 cols: C, D, E, F, G, H
    n = len(parsed)
    pct_idx = next((i for i, (_, is_p) in enumerate(parsed) if is_p), None)

    sched = parsed[0][0]
    prev = parsed[1][0]
    curr = parsed[2][0]
    stored = parsed[3][0]
    total = parsed[4][0]
    pct_val: float | None = None
    bal: float | None = None
    ret: float | None = None

    if n >= 8:
        pct_val = parsed[5][0]
        bal = parsed[6][0]
        ret = parsed[7][0]
    elif n == 7:
        if pct_idx == 5 or (0.0 <= parsed[5][0] <= 200.0 and abs(parsed[5][0] - (total / sched * 100.0 if sched else 0.0)) < 25.0):
            pct_val = parsed[5][0]
            bal = parsed[6][0]
        else:
            bal = parsed[5][0]
            ret = parsed[6][0]
    elif n == 6:
        bal = parsed[5][0]
    else:
        return None

    # Guard against accidental date/phone rows: at least one dollar column should be > 0
    if max(abs(sched), abs(prev), abs(curr), abs(total)) <= 0.0:
        return None

    app_tag = f"PA{application_no:02d}-" if application_no is not None else ""
    return {
        "sov_record_id": f"{app_tag}{item_no}",
        "application_no": application_no,
        "item_no": item_no,
        "description_of_work": desc[:240],
        "scheduled_value": round(sched, 2),
        "work_from_previous": round(prev, 2),
        "work_this_period": round(curr, 2),
        "materials_stored": round(stored, 2),
        "total_completed_and_stored": round(total, 2),
        "pct_complete": round(pct_val, 2) if pct_val is not None else (round(total / sched * 100.0, 2) if sched else 0.0),
        "balance_to_finish": round(bal, 2) if bal is not None else None,
        "retainage": round(ret, 2) if ret is not None else None,
        "_source_file": source_file,
        "_source_row": int(page_number),
    }


def extract_pay_apps_from_documents(
    flat_pages: list[dict[str, Any]],
    *,
    source_paths: dict[str, Path] | None = None,
    subprocess_env: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scan ingested document pages for AIA G702 covers and G703 SOV tables.

    Uses `pdftotext -layout` automatically on any PDF that looks like a G702/G703 pay app
    so multi-column continuation sheets parse cleanly row-by-row.

    Returns:
        `(g702_summary_rows, g703_sov_rows)`
    """
    by_file: dict[str, list[dict[str, Any]]] = {}
    for p in flat_pages:
        sf = str(p.get("source_file") or "")
        if sf:
            by_file.setdefault(sf, []).append(p)

    summary_rows: list[dict[str, Any]] = []
    sov_rows: list[dict[str, Any]] = []

    for sf, pages in by_file.items():
        pages_sorted = sorted(pages, key=lambda x: int(x.get("page_number") or 0))
        has_payapp = any(_is_g702_page(str(p.get("text") or "")) or _is_g703_page(str(p.get("text") or "")) for p in pages_sorted)
        if not has_payapp:
            continue

        # Upgrade to layout-preserved PDF text when original PDF is present
        layout_pages: list[str] | None = None
        if source_paths and sf in source_paths and str(source_paths[sf]).lower().endswith(".pdf"):
            layout_pages = _run_pdftotext_layout(source_paths[sf], env=subprocess_env)

        current_app_no: int | None = _extract_app_no("", sf)
        for idx, p in enumerate(pages_sorted):
            pno = int(p.get("page_number") or (idx + 1))
            text = (
                layout_pages[pno - 1]
                if (layout_pages is not None and 1 <= pno <= len(layout_pages))
                else str(p.get("text") or "")
            )
            page_app_no = _extract_app_no(text, "")
            if page_app_no is not None:
                current_app_no = page_app_no

            g702 = parse_g702_cover_page(text, sf, pno)
            if g702 is not None:
                if g702["application_no"] is None and current_app_no is not None:
                    g702["application_no"] = current_app_no
                summary_rows.append(g702)

            if _is_g703_page(text):
                for line in text.splitlines():
                    sov = _parse_g703_row_line(line, current_app_no, sf, pno)
                    if sov is not None:
                        sov_rows.append(sov)

    return summary_rows, sov_rows


# ---------------------------------------------------------------------------
# Excel / CSV G703 Column Mapping (Detects Pay-App Tables Already in SQLite)
# ---------------------------------------------------------------------------

@dataclass
class G703ColumnMap:
    table_name: str
    id_col: str
    app_col: str | None
    item_col: str | None
    desc_col: str | None
    scheduled_col: str
    prev_col: str
    curr_col: str
    stored_col: str | None
    total_col: str
    balance_col: str | None
    retainage_col: str | None


def detect_g703_table_map(table_name: str, columns: list[str]) -> G703ColumnMap | None:
    """Detect if a SQLite table (from PDF or Excel/CSV) is a G703 Schedule of Values."""
    col_low = {c.lower(): c for c in columns}

    def _find(*patterns: str) -> str | None:
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            for low, orig in col_low.items():
                if rx.search(low):
                    return orig
        return None

    sched = _find(r"scheduled?_value", r"\bscheduled\b", r"contract_value", r"budget_value")
    prev = _find(r"from_prev", r"work_from_prev", r"prev(?:ious)?_app", r"prior_billed", r"prev(?:ious)?_billed")
    curr = _find(r"this_period", r"work_this_period", r"current_period", r"current_billed")
    total = _find(r"total_completed", r"completed_and_stored", r"total_billed_to_date")
    if not (sched and prev and curr and total):
        return None

    stored = _find(r"materials?_stored", r"stored_mat", r"presently_stored")
    bal = _find(r"balance_to_finish", r"\bbalance\b")
    ret = _find(r"\bretainage\b", r"\bretention\b")
    app = _find(r"application_no", r"pay_app_no", r"draw_no", r"app_no")
    item = _find(r"item_no", r"line_no", r"cost_code", r"csi_code")
    desc = _find(r"description_of_work", r"description", r"scope", r"line_item")
    id_col = _find(r"sov_record_id", r"record_id", r"row_id") or item or desc or columns[0]

    return G703ColumnMap(
        table_name=table_name,
        id_col=id_col,
        app_col=app,
        item_col=item,
        desc_col=desc,
        scheduled_col=sched,
        prev_col=prev,
        curr_col=curr,
        stored_col=stored,
        total_col=total,
        balance_col=bal,
        retainage_col=ret,
    )


# ---------------------------------------------------------------------------
# Code Mode SQL Rule Synthesizer (Blackboard-Grounded Pay-App Invariants)
# ---------------------------------------------------------------------------

def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _extract_contract_retainage_spec(
    all_units: list[dict[str, Any]],
) -> tuple[float | None, float | None, dict[str, Any] | None]:
    """Read retainage rate (and optional 50%-complete step-down) from Blackboard units.

    Returns `(initial_pct, stepdown_pct, best_unit)` where pcts are floats like `10.0` or `5.0`.
    """
    best_u: dict[str, Any] | None = None
    best_score = -1
    for u in all_units:
        txt = str(u.get("text") or "")
        low = txt.lower()
        if "retainage" not in low and "retention" not in low:
            continue
        score = low.count("retainage") * 3 + low.count("retention") * 2
        if re.search(r"\b(?:five|ten|5|10)\s*(?:\(\d+\))?\s*(?:%|percent)", low):
            score += 5
        if score > best_score:
            best_score = score
            best_u = u

    if not best_u:
        return None, None, None

    txt = str(best_u.get("text") or "")
    low = txt.lower()
    word_map = {"five": 5.0, "ten": 10.0, "fifteen": 15.0, "two": 2.0, "three": 3.0, "eight": 8.0}
    pcts: list[float] = []
    for m in re.finditer(
        r"\b(five|ten|fifteen|two|three|eight)\s*(?:\(\s*\d+(?:\.\d+)?\s*%?\s*\))?\s*percent|\b(\d{1,2}(?:\.\d+)?)\s*(?:%|percent)\b",
        low,
    ):
        if m.group(1):
            v = word_map.get(m.group(1))
        else:
            try:
                v = float(m.group(2))
            except (TypeError, ValueError):
                v = None
        if v is not None and 1.0 <= v <= 20.0:
            pcts.append(v)

    if not pcts:
        return None, None, best_u

    initial = pcts[0]
    stepdown: float | None = None
    if re.search(r"50\s*(?:%|percent)|fifty\s*(?:\(50\))?\s*percent|half\s+complete", low):
        lower_pcts = [p for p in pcts[1:] if p < initial]
        if lower_pcts:
            stepdown = lower_pcts[0]
        elif re.search(r"no\s+(?:further|additional)\s+retainage|reduce[ds]?\s+to\s+(?:0|zero)", low):
            stepdown = 0.0
    return initial, stepdown, best_u


def _pick_payapp_citation(
    all_units: list[dict[str, Any]],
    keywords: tuple[str, ...],
    fallback_cite: dict[str, Any],
    pick_quote_fn: Any,
    corpus: Any,
    primary_doc: str,
) -> dict[str, Any]:
    best_u: dict[str, Any] | None = None
    best_sc = 0
    for u in all_units:
        txt = str(u.get("text") or "")
        low = txt.lower()
        sc = sum(2 if kw in low else 0 for kw in keywords)
        if sc > best_sc:
            best_sc = sc
            best_u = u
    if not best_u:
        return dict(fallback_cite)
    doc = str(best_u.get("doc") or primary_doc)
    page = int(best_u.get("page") or 1)
    q = pick_quote_fn(str(best_u.get("text") or ""), corpus=corpus, doc=doc, page=page)
    if not q:
        return dict(fallback_cite)
    return {
        "doc": doc,
        "pages": [page],
        "clause_ref": str(best_u.get("heading") or f"Page {page}"),
        "verbatim_quote": q,
    }


def synthesize_pay_app_rules(
    *,
    ledger_db: str | Path,
    ledger_profile: dict[str, Any],
    primary_tables: list[str],
    all_units: list[dict[str, Any]],
    fallback_cite: dict[str, Any],
    pick_quote_fn: Any,
    corpus: Any,
    primary_doc: str,
) -> list[dict[str, Any]]:
    """Synthesize deterministic Code-Mode SQL audit rules for AIA G702 / G703 pay apps.

    Only emits rules that actually have matching columns AND >0 dry-run violations on the
    ledger so clean pay apps stay 0-FP while every real math, over-bill, retainage, or
    draw-over-draw tamper error is caught with 100% deterministic precision.
    """
    tables_meta = ledger_profile.get("tables") or {}
    candidate_tables = list(dict.fromkeys(list(primary_tables) + [t for t in tables_meta if t in ("pay_app_sov", "pay_app_summary")]))

    sov_maps: list[G703ColumnMap] = []
    has_g702_summary = "pay_app_summary" in tables_meta

    for tname in candidate_tables:
        tinfo = tables_meta.get(tname) or {}
        cols = [str(c.get("name") or "") for c in (tinfo.get("columns") or [])]
        gmap = detect_g703_table_map(tname, cols)
        if gmap is not None:
            sov_maps.append(gmap)

    if not sov_maps and not has_g702_summary:
        return []

    conn = sqlite3.connect(f"{Path(ledger_db).resolve().as_uri()}?mode=ro", uri=True)
    rules: list[dict[str, Any]] = []
    try:
        def _has_hits(sql: str) -> bool:
            try:
                row = conn.execute(sql).fetchone()
                return row is not None
            except sqlite3.Error:
                return False

        pay_cite = _pick_payapp_citation(
            all_units,
            ("application for payment", "schedule of values", "progress payment", "certificate for payment"),
            fallback_cite,
            pick_quote_fn,
            corpus,
            primary_doc,
        )
        ret_pct, ret_stepdown, ret_unit = _extract_contract_retainage_spec(all_units)
        if ret_unit is not None:
            ret_doc = str(ret_unit.get("doc") or primary_doc)
            ret_page = int(ret_unit.get("page") or 1)
            ret_quote = pick_quote_fn(str(ret_unit.get("text") or ""), corpus=corpus, doc=ret_doc, page=ret_page)
            ret_cite = {
                "doc": ret_doc,
                "pages": [ret_page],
                "clause_ref": str(ret_unit.get("heading") or f"Retainage Clause (p.{ret_page})"),
                "verbatim_quote": ret_quote or fallback_cite.get("verbatim_quote", ""),
            }
        else:
            ret_cite = pay_cite

        # 1. G703 Schedule of Values Rules
        for gm in sov_maps:
            qt = _q(gm.table_name)
            qid = _q(gm.id_col)
            qsched = _q(gm.scheduled_col)
            qprev = _q(gm.prev_col)
            qcurr = _q(gm.curr_col)
            qtot = _q(gm.total_col)
            qstor = f"COALESCE({_q(gm.stored_col)}, 0.0)" if gm.stored_col else "0.0"
            desc_sel = f"COALESCE({_q(gm.desc_col)}, '') AS line_desc" if gm.desc_col else "'' AS line_desc"
            src_cols = [str(c.get("name") or "") for c in (tables_meta.get(gm.table_name, {}).get("columns") or [])]
            has_src_meta = "_source_file" in src_cols and "_source_row" in src_cols
            meta_sel = ", _source_file, _source_row" if has_src_meta else ""
            tag = re.sub(r"[^A-Za-z0-9]+", "_", gm.table_name).upper()[:24]

            # 1a. Horizontal Row Math: prev + curr + stored == total_completed
            sql_row = (
                f"SELECT {qid} AS record_id, {desc_sel}, "
                f"ROUND({qprev} + {qcurr} + {qstor}, 2) AS expected_total, "
                f"ROUND({qtot}, 2) AS billed_total, "
                f"ROUND(ABS({qtot} - ({qprev} + {qcurr} + {qstor})), 2) AS overcharge_usd{meta_sel} "
                f"FROM {qt} "
                f"WHERE {qprev} IS NOT NULL AND {qcurr} IS NOT NULL AND {qtot} IS NOT NULL "
                f"AND ABS({qtot} - ({qprev} + {qcurr} + {qstor})) > 0.02"
            )
            if _has_hits(sql_row):
                rules.append({
                    "rule_id": f"PA_G703_ROW_MATH_{tag}",
                    "category": "pay_app_math_error",
                    "title": f"AIA G703 Row Math Error ({gm.table_name})",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "contract_citation": pay_cite,
                    "params": {
                        "source_table": gm.table_name,
                        "sql": sql_row,
                        "formula_template": "Previous + This Period + Stored = ${expected_total:,.2f} vs Stated Total ${billed_total:,.2f} (diff ${overcharge_usd:,.2f})",
                        "summary_template": "SOV item {record_id} ({line_desc}): G703 row total ${billed_total:,.2f} does not equal D+E+F (${expected_total:,.2f}) -> ${overcharge_usd:,.2f} discrepancy.",
                    },
                })

            # 1b. Over-billing past approved Scheduled Value (>100%)
            sql_over = (
                f"SELECT {qid} AS record_id, {desc_sel}, "
                f"ROUND({qsched}, 2) AS scheduled_val, "
                f"ROUND({qtot}, 2) AS total_billed, "
                f"ROUND({qtot} - {qsched}, 2) AS overcharge_usd{meta_sel} "
                f"FROM {qt} "
                f"WHERE {qsched} IS NOT NULL AND {qtot} IS NOT NULL "
                f"AND {qsched} > 0 AND {qtot} > {qsched} + 0.02"
            )
            if _has_hits(sql_over):
                rules.append({
                    "rule_id": f"PA_G703_OVERBILLED_{tag}",
                    "category": "pay_app_overbilling",
                    "title": f"AIA G703 Line Over-Billed Past Scheduled Value ({gm.table_name})",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "contract_citation": pay_cite,
                    "params": {
                        "source_table": gm.table_name,
                        "sql": sql_over,
                        "formula_template": "Total Completed ${total_billed:,.2f} > Scheduled Value ${scheduled_val:,.2f} -> Over-billed by ${overcharge_usd:,.2f}",
                        "summary_template": "SOV item {record_id} ({line_desc}): Billed ${total_billed:,.2f} exceeds approved Scheduled Value ${scheduled_val:,.2f} by ${overcharge_usd:,.2f}.",
                    },
                })

            # 1c. Balance-to-Finish math error: scheduled - total == balance
            if gm.balance_col:
                qbal = _q(gm.balance_col)
                sql_bal = (
                    f"SELECT {qid} AS record_id, {desc_sel}, "
                    f"ROUND({qsched} - {qtot}, 2) AS expected_balance, "
                    f"ROUND({qbal}, 2) AS stated_balance, "
                    f"ROUND(ABS(({qsched} - {qtot}) - {qbal}), 2) AS overcharge_usd{meta_sel} "
                    f"FROM {qt} "
                    f"WHERE {qsched} IS NOT NULL AND {qtot} IS NOT NULL AND {qbal} IS NOT NULL "
                    f"AND ABS(({qsched} - {qtot}) - {qbal}) > 0.02"
                )
                if _has_hits(sql_bal):
                    rules.append({
                        "rule_id": f"PA_G703_BALANCE_MATH_{tag}",
                        "category": "pay_app_math_error",
                        "title": f"AIA G703 Balance-to-Finish Math Error ({gm.table_name})",
                        "severity": "medium",
                        "check_type": "sql_assertion",
                        "contract_citation": pay_cite,
                        "params": {
                            "source_table": gm.table_name,
                            "sql": sql_bal,
                            "formula_template": "Scheduled - Total Completed = ${expected_balance:,.2f} vs Stated Balance ${stated_balance:,.2f}",
                            "summary_template": "SOV item {record_id} ({line_desc}): Balance to Finish ${stated_balance:,.2f} disagrees with C-G (${expected_balance:,.2f}).",
                        },
                    })

            # 1d. Retainage Shortfall grounded in O(log N) Blackboard contract %
            if gm.retainage_col and ret_pct is not None:
                qret = _q(gm.retainage_col)
                rate = round(ret_pct / 100.0, 4)
                if ret_stepdown is not None:
                    sd_rate = round(ret_stepdown / 100.0, 4)
                    req_expr = (
                        f"CASE WHEN {qsched} > 0 AND ({qtot} / {qsched}) > 0.50 "
                        f"THEN ({qsched} * 0.50 * {rate}) + (({qtot} - {qsched} * 0.50) * {sd_rate}) "
                        f"ELSE {qtot} * {rate} END"
                    )
                    ret_desc = f"{ret_pct:g}% (step-down to {ret_stepdown:g}% after 50%)"
                else:
                    req_expr = f"({qtot} * {rate})"
                    ret_desc = f"{ret_pct:g}%"
                sql_ret = (
                    f"SELECT {qid} AS record_id, {desc_sel}, "
                    f"ROUND({qtot}, 2) AS total_billed, "
                    f"ROUND({req_expr}, 2) AS required_retainage, "
                    f"ROUND({qret}, 2) AS withheld_retainage, "
                    f"ROUND(({req_expr}) - {qret}, 2) AS overcharge_usd{meta_sel} "
                    f"FROM {qt} "
                    f"WHERE {qtot} > 0 AND {qret} IS NOT NULL "
                    f"AND {qret} < ({req_expr}) - 1.00"
                )
                if _has_hits(sql_ret):
                    rules.append({
                        "rule_id": f"PA_G703_RETAINAGE_{tag}",
                        "category": "retainage_shortfall",
                        "title": f"Unwithheld Contract Retainage ({ret_desc}) on {gm.table_name}",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "contract_citation": ret_cite,
                        "params": {
                            "source_table": gm.table_name,
                            "sql": sql_ret,
                            "formula_template": f"Required Retainage ({ret_desc}) ${{required_retainage:,.2f}} vs Withheld ${{withheld_retainage:,.2f}} -> Shortfall ${{overcharge_usd:,.2f}}",
                            "summary_template": f"SOV item {{record_id}} ({{line_desc}}): Withheld ${{withheld_retainage:,.2f}} retainage vs contract {ret_desc} (${{required_retainage:,.2f}}) -> ${{overcharge_usd:,.2f}} shortfall.",
                        },
                    })

            # 1e. Draw-over-Draw Integrity (Detects stealth tampering with "Previous Applications" between draws!)
            if gm.app_col and gm.item_col:
                qapp = _q(gm.app_col)
                qitem = _q(gm.item_col)
                meta_b = ", b._source_file, b._source_row" if has_src_meta else ""
                sql_dod = (
                    f"SELECT b.{qid} AS record_id, "
                    f"a.{qapp} AS prev_app_no, b.{qapp} AS curr_app_no, "
                    f"ROUND(a.{qtot}, 2) AS prior_app_total, "
                    f"ROUND(b.{qprev}, 2) AS claimed_prev_billed, "
                    f"ROUND(ABS(b.{qprev} - a.{qtot}), 2) AS overcharge_usd{meta_b} "
                    f"FROM {qt} a "
                    f"JOIN {qt} b ON a.{qitem} = b.{qitem} AND b.{qapp} = a.{qapp} + 1 "
                    f"WHERE a.{qtot} IS NOT NULL AND b.{qprev} IS NOT NULL "
                    f"AND ABS(b.{qprev} - a.{qtot}) > 0.02"
                )
                if _has_hits(sql_dod):
                    rules.append({
                        "rule_id": f"PA_DRAW_OVER_DRAW_TAMPER_{tag}",
                        "category": "draw_over_draw_mismatch",
                        "title": f"Draw-over-Draw Prior-Billed Tampering ({gm.table_name})",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "contract_citation": pay_cite,
                        "params": {
                            "source_table": gm.table_name,
                            "sql": sql_dod,
                            "formula_template": "Pay App #{prev_app_no} Total Completed ${prior_app_total:,.2f} != Pay App #{curr_app_no} 'From Previous' ${claimed_prev_billed:,.2f} (diff ${overcharge_usd:,.2f})",
                            "summary_template": "SOV item {record_id}: Pay App #{curr_app_no} claims ${claimed_prev_billed:,.2f} prior billed, but Pay App #{prev_app_no} closed at ${prior_app_total:,.2f} (${overcharge_usd:,.2f} mismatch).",
                        },
                    })

        # 2. G702 Cover Sheet Roll-Up & Cross-Foot Rules
        if has_g702_summary:
            sql_g702_math = (
                "SELECT pay_app_id AS record_id, application_no, "
                "ROUND(original_contract_sum + COALESCE(net_change_by_change_orders, 0.0), 2) AS expected_sum, "
                "ROUND(contract_sum_to_date, 2) AS stated_sum, "
                "ROUND(total_completed_and_stored - COALESCE(retainage_total, 0.0), 2) AS expected_earned, "
                "ROUND(total_earned_less_retainage, 2) AS stated_earned, "
                "ROUND(total_earned_less_retainage - COALESCE(less_previous_certificates, 0.0), 2) AS expected_due, "
                "ROUND(current_payment_due, 2) AS stated_due, "
                "ROUND(MAX("
                "  ABS(COALESCE(contract_sum_to_date, 0.0) - (COALESCE(original_contract_sum, 0.0) + COALESCE(net_change_by_change_orders, 0.0))),"
                "  ABS(COALESCE(total_earned_less_retainage, 0.0) - (COALESCE(total_completed_and_stored, 0.0) - COALESCE(retainage_total, 0.0))),"
                "  ABS(COALESCE(current_payment_due, 0.0) - (COALESCE(total_earned_less_retainage, 0.0) - COALESCE(less_previous_certificates, 0.0)))"
                "), 2) AS overcharge_usd, _source_file, _source_row "
                "FROM pay_app_summary "
                "WHERE (original_contract_sum IS NOT NULL AND contract_sum_to_date IS NOT NULL "
                "       AND ABS(contract_sum_to_date - (original_contract_sum + COALESCE(net_change_by_change_orders, 0.0))) > 0.02) "
                "   OR (total_completed_and_stored IS NOT NULL AND total_earned_less_retainage IS NOT NULL "
                "       AND ABS(total_earned_less_retainage - (total_completed_and_stored - COALESCE(retainage_total, 0.0))) > 0.02) "
                "   OR (total_earned_less_retainage IS NOT NULL AND current_payment_due IS NOT NULL "
                "       AND ABS(current_payment_due - (total_earned_less_retainage - COALESCE(less_previous_certificates, 0.0))) > 0.02)"
            )
            if _has_hits(sql_g702_math):
                rules.append({
                    "rule_id": "PA_G702_COVER_ROLLUP_MATH",
                    "category": "pay_app_cover_math_error",
                    "title": "AIA G702 Cover Sheet Roll-Up Math Error",
                    "severity": "high",
                    "check_type": "sql_assertion",
                    "contract_citation": pay_cite,
                    "params": {
                        "source_table": "pay_app_summary",
                        "sql": sql_g702_math,
                        "formula_template": "G702 Cover Due=${stated_due:,.2f} vs Expected=${expected_due:,.2f} (Earned=${stated_earned:,.2f} vs ${expected_earned:,.2f}) -> diff=${overcharge_usd:,.2f}",
                        "summary_template": "Pay App {record_id}: AIA G702 cover sheet arithmetic does not foot (discrepancy ${overcharge_usd:,.2f}).",
                    },
                })

            if "pay_app_sov" in tables_meta:
                sql_xfoot = (
                    "SELECT s.pay_app_id AS record_id, s.application_no, "
                    "ROUND(s.total_completed_and_stored, 2) AS cover_total, "
                    "ROUND(SUM(g.total_completed_and_stored), 2) AS sov_sum, "
                    "ROUND(ABS(s.total_completed_and_stored - SUM(g.total_completed_and_stored)), 2) AS overcharge_usd, "
                    "s._source_file, s._source_row "
                    "FROM pay_app_summary s "
                    "JOIN pay_app_sov g ON s.application_no = g.application_no "
                    "WHERE s.total_completed_and_stored IS NOT NULL "
                    "GROUP BY s.pay_app_id, s.application_no "
                    "HAVING ABS(s.total_completed_and_stored - SUM(g.total_completed_and_stored)) > 0.05"
                )
                if _has_hits(sql_xfoot):
                    rules.append({
                        "rule_id": "PA_G702_VS_G703_CROSSFOOT",
                        "category": "pay_app_crossfoot_error",
                        "title": "AIA G702 Cover Total Does Not Match G703 Schedule of Values",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "contract_citation": pay_cite,
                        "params": {
                            "source_table": "pay_app_summary",
                            "sql": sql_xfoot,
                            "formula_template": "G702 Cover Line 4 (${cover_total:,.2f}) != SUM(G703 SOV) (${sov_sum:,.2f}) -> diff=${overcharge_usd:,.2f}",
                            "summary_template": "Pay App {record_id}: G702 Cover Sheet claims ${cover_total:,.2f} completed, but attached G703 lines sum to ${sov_sum:,.2f} (${overcharge_usd:,.2f} mismatch).",
                        },
                    })
    finally:
        conn.close()

    return rules
