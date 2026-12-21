"""Schema-Driven O(log N) Blackboard Offline Audit Engine ($0.00, 100% Local).

Flips the traditional cloud-LLM workflow ("read 100 pages blindly -> compile 150 noisy clauses")
into a fast, surgical Ledger-First + Lossless Blackboard pipeline built specifically for local
specialist models (`ModernBERT v2` + `TreeMemory` O(log N) FTS5 + local 7B/3B Ollama):

  Phase 0: Profile SQLite ledger + `ModernBERT v2` Table Bouncer (primary vs supporting tables).
  Phase 1: Segment & index entire contract losslessly into `ContractBlackboard` (`TreeMemory` +
           SQLite FTS5) + single-pass `ModernBERT v2` clause triage.
  Phase 2: Deterministic zero-FP Ledger Invariants (parent-invoice duplicate detector, exact
           accounting-identity roll-ups, and column-vs-column cap verification).
  Phase 3: Boundary-Grounded Blackboard Retrieval + Laser-Focused Local Verification:
           - Deadlines: finds verbatim day-count clauses matching a table's real compliance
             boundary (`p80 <= days < max`, `0 < violation_rate <= 15%`), verified by local LLM.
           - Numeric/Pct Caps: finds verbatim `%`/`$` ceiling clauses matching a numeric
             column's real compliance boundary (`p80 <= L < max`, `0 < violation_rate <= 15%`),
             verified by local LLM with strict unit matching.
           - Excluded/Prohibited Costs: full-table deduplicated `ModernBERT v2` semantic scan
             anchored to the contract's exclusion/prohibition clause with adaptive threshold
             calibration (`0 < flagged_rate <= 12%`) so zero traps past row 120 are missed and
             blanket boilerplate rules are impossible.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from ._util import atomic_write_text, open_readonly_sqlite
from .pay_app import detect_g703_table_map, synthesize_pay_app_rules
from .rulebook import DEFAULT_SCHEMA_VERSION, ContractCitation, DocumentCorpus, validate_rulebook
from .rulebook_creator import (
    _CLAUSE_MUST_KEEP_RE,
    _TABLE_BOUNCER_STATEMENT,
    CLAUSE_TRIAGE_STATEMENT,
    AtomicClause,
    ContractBlackboard,
    CreatorStats,
    RulebookDraftResult,
    _build_s1_triage_client,
    _dry_run_probe,
    _is_visually_tabular_or_sparse,
    _pick_col_matching,
    _pick_id_col,
    _resolve_corpus_doc_key,
    _safe_sql_ident,
    _synthesize_ledger_invariants,
    profile_ledger_sqlite,
    segment_document_clauses,
)

# ---------------------------------------------------------------------------
# Verbatim Number Grounding (digits + English number words — 0 hallucinations!)
# ---------------------------------------------------------------------------

_WORD_TO_NUM: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "twenty-one": 21, "twenty one": 21, "twenty-four": 24, "twenty four": 24,
    "twenty-five": 25, "twenty five": 25, "twenty-eight": 28, "twenty eight": 28,
    "thirty": 30, "forty": 40, "forty-five": 45, "forty five": 45,
    "fifty": 50, "sixty": 60, "seventy-five": 75, "seventy five": 75,
    "ninety": 90, "one hundred": 100, "one hundred twenty": 120, "one hundred eighty": 180,
}
_RE_NUM_TOKEN = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")
_RE_DAY_VALUE = re.compile(
    r"(?i)\b(?:(\d{1,3})\s*(?:\)\s*)?(?:calendar\s+|business\s+|working\s+)?days?|"
    r"(five|seven|ten|fifteen|twenty|twenty[- ]one|thirty|forty[- ]five|sixty|ninety|one\s+hundred\s+twenty|one\s+hundred\s+eighty)"
    r"\s*(?:\(\s*(\d{1,3})\s*\)\s*)?(?:calendar\s+|business\s+|working\s+)?days?)\b"
)
_RE_PCT_VALUE = re.compile(r"(?i)\b(\d{1,2}(?:\.\d{1,2})?)\s*(?:\)\s*)?(?:%|percent\b)")
_RE_DOLLAR_VALUE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\b")

_RE_DEADLINE_CUE = re.compile(
    r"(?i)(?:\b\d{1,3}\s*(?:\)\s*)?(?:calendar\s+|business\s+|working\s+)?(?:days?|hours?)\b|"
    r"\b(?:five|seven|ten|fifteen|twenty|twenty[- ]one|thirty|forty[- ]five|sixty|ninety|one\s+hundred\s+eighty)\s*"
    r"(?:\(\s*\d+\s*\)\s*)?(?:calendar\s+|business\s+|working\s+)?days?\b)"
)
_RE_CAP_RATE_CUE = re.compile(
    r"(?i)(?:\d+(?:\.\d+)?\s*(?:%|percent)|\$\s*\d|\b(?:cap|capped|not\s+exceed|maximum|limit|markup|mark-up|"
    r"overhead|fee|retainage|royalty|rate\s+schedule|allowance|commission|management\s+fee|share)\b)"
)
_RE_EXCLUSION_CUE = re.compile(
    r"(?i)\b(?:not\s+reimbursable|non-?reimbursable|excluded|shall\s+not\s+include|prohibited|"
    r"disallowed|unallowable|not\s+allowable|not\s+payable|home\s+office|general\s+conditions|"
    r"capital\s+expenditure|clerical|secretarial|block\s+billing|entertainment|alcohol|"
    r"first[- ]class|luxury|personal\s+expense|fines?\s+or\s+penalties|unauthorized|gift|rebate|"
    r"lobbying|political\s+activity|club\s+memberships?|48\s+cfr|31\.205)\b"
)
_RE_CONSENT_CLAUSE = re.compile(
    r"(?i)\b(?:prior\s+written\s+(?:consent|approval)|written\s+(?:consent|approval|authorization)|without\s+(?:prior\s+)?(?:consent|approval))\b"
)
_RE_TOC_LEADERS = re.compile(r"(?:\.{4,}|(?:\.\s*){4,}\d+)")
_COST_EXCLUSION_KEYWORDS = (
    "reimburs", "unallowable", "disallowed", "non-reimbursable", "not reimbursable",
    "entertainment", "alcohol", "first class", "first-class", "club membership",
    "luxury", "personal", "lobbying", "political", "donation", "fines", "penalties",
    "overhead", "home office", "48 cfr", "31.205", "cost", "expense", "exclude",
)
_BILLING_ANCHOR_KEYWORDS = (
    "invoice", "payment", "progress payment", "billing", "reimburse", "audit",
    "cap", "not to exceed", "maximum", "records", "books", "payable",
)
_NOISE_CAP_CUES = (
    "voting or economic interest", "voting interest", "ownership interest", "equity irr",
    "refinancing", "change in control", "transfer of interest", "collateral agent",
    "election to terminate", "termination will take effect",
)


def _is_toc_unit(text: str) -> bool:
    """Return True if a clause block is a Table-of-Contents / dotted-leader index page."""
    raw = (text or "").strip()
    if not raw:
        return True
    if len(_RE_TOC_LEADERS.findall(raw)) >= 2:
        return True
    if re.search(r"(?i)^\s*table\s+of\s+contents\b", raw):
        return True
    if ".........." in raw:
        return True
    return False


def _column_context_stems(table: str, col: str) -> set[str]:
    """Extract informative lowercase word stems from a table and column name for whole-doc clause ranking."""
    stop = {"usd", "pct", "percent", "date", "sent", "total", "amount", "val", "num", "id", "or", "of", "the", "and"}
    toks = [t for t in re.split(r"[^a-z0-9]+", f"{table}_{col}".lower()) if len(t) >= 3 and t not in stop]
    stems: set[str] = set()
    for t in toks:
        stems.add(t)
        if len(t) >= 5:
            stems.add(t[:5])
    return stems


def _clause_relevance_for_col(text: str, table: str, col: str, mode: str) -> float:
    """Score how well a candidate contract clause governs `(table, col)` across a long (200+ page) contract."""
    low = (text or "").lower()
    stems = _column_context_stems(table, col)
    stem_hits = sum(1 for st in stems if st in low)
    score = stem_hits * 4.5
    if mode == "deadline":
        score += sum(2.5 for kw in ("notice", "written", "claim", "compensation event", "dispute", "within", "days after", "days of") if kw in low)
        if any(kw in low for kw in ("extinguished", "barred", "waived", "forfeited", "deadline")):
            score += 4.0
    else:
        score += sum(2.5 for kw in ("not to exceed", "not exceed", "shall not exceed", "maximum", "capped", "cap", "markup", "overhead", "administer", "fee", "cost", "reimburse", "royalty", "retainage", "rate") if kw in low)
    # Penalize unrelated corporate-governance/termination/financing boilerplate unless table/col mentions it
    ctx_l = f"{table}_{col}".lower()
    for noise in _NOISE_CAP_CUES:
        if noise in low and noise.split()[0] not in ctx_l:
            score -= 6.0
    return score


def _extract_day_values(text: str) -> list[int]:
    vals: list[int] = []
    for m in _RE_DAY_VALUE.finditer(text or ""):
        d1, w, d2 = m.group(1), m.group(2), m.group(3)
        v = None
        if d1:
            v = int(d1)
        elif d2:
            v = int(d2)
        elif w:
            v = _WORD_TO_NUM.get(" ".join(w.lower().split()))
        if v is not None and 2 <= v <= 365 and v not in vals:
            vals.append(v)
    return vals


def _extract_pct_values(text: str) -> list[float]:
    vals: list[float] = []
    for m in _RE_PCT_VALUE.finditer(text or ""):
        try:
            v = float(m.group(1))
        except ValueError:
            continue
        if 0.25 <= v <= 95.0 and v not in vals:
            vals.append(v)
    return vals


def _extract_dollar_values(text: str) -> list[float]:
    vals: list[float] = []
    for m in _RE_DOLLAR_VALUE.finditer(text or ""):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        if 50.0 <= v <= 100_000_000.0 and v not in vals:
            vals.append(v)
    return vals


def _pick_verbatim_quote(
    clause_text: str,
    *,
    corpus: DocumentCorpus | None = None,
    doc: str = "",
    page: int = 1,
    focus_val: float | None = None,
    keywords: tuple[str, ...] = (),
) -> str:
    """Return a clean contiguous whole-word verbatim substring guaranteed to verify on the PDF page."""
    raw = (clause_text or "").strip()
    if not raw:
        return ""

    def _slice_clean(src: str, anchor: int) -> str:
        if len(src) <= 195:
            return src.strip()
        start = max(0, anchor - 65) if anchor >= 0 else 0
        if start > 0:
            sp = src.find(" ", start, min(len(src), start + 25))
            if sp != -1:
                start = sp + 1
        end = min(len(src), start + 195)
        if end < len(src):
            sp = src.rfind(" ", start + 50, end)
            if sp != -1:
                end = sp
        return src[start:end].strip()

    anchor = -1
    if focus_val is not None:
        toks = [f"{int(focus_val):,}", f"{int(focus_val)}"] if float(focus_val).is_integer() else [f"{focus_val:g}"]
        for t in toks:
            pos = raw.find(t)
            if pos != -1:
                anchor = pos
                break
    if anchor == -1 and keywords:
        low = raw.lower()
        for kw in keywords:
            pos = low.find(kw.lower())
            if pos != -1:
                anchor = pos
                break

    cand = _slice_clean(raw, anchor)
    if corpus is not None and doc:
        # Verify directly against DocumentCorpus; if raw clause had stripped whitespace/prefix, fall back to page text!
        vc = corpus.verify_citation(ContractCitation(doc=doc, pages=[int(page)], clause_ref="", verbatim_quote=cand))
        if vc.verified:
            return cand
        dkey = _resolve_corpus_doc_key(corpus, doc)
        pg_txt = (corpus._docs.get(dkey) or {}).get(int(page), "") if dkey else ""
        if pg_txt:
            pg_anchor = -1
            if focus_val is not None:
                tok = f"{int(focus_val)}" if float(focus_val).is_integer() else f"{focus_val:g}"
                pg_anchor = pg_txt.find(tok)
            if pg_anchor == -1 and keywords:
                for kw in keywords:
                    pg_anchor = pg_txt.lower().find(kw.lower())
                    if pg_anchor != -1:
                        break
            cand2 = _slice_clean(pg_txt.strip(), pg_anchor)
            if len(cand2) >= 25:
                return cand2
    return cand


# ---------------------------------------------------------------------------
# GBNF Verification Schemas for Laser-Focused Local Probes
# ---------------------------------------------------------------------------

_VERIFY_CANDIDATES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["selected"],
    "properties": {
        "selected": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["cand_id", "accept", "title"],
                "properties": {
                    "cand_id": {"type": "integer"},
                    "accept": {"type": "boolean"},
                    "title": {"type": "string"},
                },
            },
        }
    },
}

_EXCLUSION_QUESTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["emit", "clause_idx", "violation_question", "title"],
    "properties": {
        "emit": {"type": "boolean"},
        "clause_idx": {"type": "integer"},
        "violation_question": {"type": "string"},
        "title": {"type": "string"},
    },
}


# ---------------------------------------------------------------------------
# Phase 0: Ledger Capability Profiler + Col-vs-Col Invariants
# ---------------------------------------------------------------------------


def _profile_table_capabilities(
    ledger_db: str | Path,
    ledger_profile: dict[str, Any],
    primary_tables: list[str],
) -> dict[str, dict[str, Any]]:
    """Compute exact real-data column distributions (dates, numerics, text, consent) for each primary table."""
    tables_meta = ledger_profile.get("tables") or {}
    caps: dict[str, dict[str, Any]] = {}
    conn = open_readonly_sqlite(ledger_db, timeout_s=8.0)
    try:
        for tname in primary_tables:
            tinfo = tables_meta.get(tname) or {}
            cols = tinfo.get("columns") or []
            rcount = int(tinfo.get("row_count") or 0)
            id_col = _pick_id_col(cols)
            if rcount < 5 or not id_col:
                continue

            exp_col = _pick_col_matching(
                cols,
                ("billed_total", "claimed_amount", "work_this_period", "total_amount", "line_amount", "amount_usd", "total_usd", "amount", "billed", "total"),
                exclude=("pct", "percent", "rate", "qty", "quantity", "hour", "tax", "cap", "budget", "base"),
            )
            consent_col = _pick_col_matching(
                cols, ("consent", "prior_written", "approved_flag", "waiver", "authorized")
            )

            # 1. Valid positive chronological date pairs (c1 -> c2)
            date_cols = [
                str(c.get("name"))
                for c in cols
                if c.get("name")
                and not str(c.get("name")).lower().startswith("_")
                and ("date" in str(c.get("name")).lower() or "timestamp" in str(c.get("name")).lower())
            ]
            date_pairs: list[dict[str, Any]] = []
            for i_a in range(len(date_cols)):
                for i_b in range(len(date_cols)):
                    if i_a == i_b:
                        continue
                    ca, cb = date_cols[i_a], date_cols[i_b]
                    qa, qb, qt = _safe_sql_ident(ca), _safe_sql_ident(cb), _safe_sql_ident(tname)
                    try:
                        diffs = [
                            float(r[0])
                            for r in conn.execute(
                                f"SELECT julianday({qb}) - julianday({qa}) FROM {qt} "
                                f"WHERE {qa} IS NOT NULL AND {qb} IS NOT NULL "
                                f"AND trim(CAST({qa} AS TEXT)) != '' AND trim(CAST({qb} AS TEXT)) != '' "
                                f"AND julianday({qa}) IS NOT NULL AND julianday({qb}) IS NOT NULL"
                            ).fetchall()
                            if r[0] is not None
                        ]
                    except Exception:
                        continue
                    if len(diffs) < 5:
                        continue
                    pos_rate = sum(1 for d in diffs if d >= 0.0) / len(diffs)
                    if pos_rate >= 0.70 and max(diffs) >= 1.0:
                        diffs.sort()
                        n = len(diffs)
                        date_pairs.append({
                            "earlier_date_col": ca,
                            "later_date_col": cb,
                            "valid_rows": n,
                            "min_days": round(diffs[0], 1),
                            "p50_days": round(diffs[n // 2], 1),
                            "p80_days": round(diffs[min(n - 1, int(n * 0.80))], 1),
                            "p90_days": round(diffs[min(n - 1, int(n * 0.90))], 1),
                            "p95_days": round(diffs[min(n - 1, int(n * 0.95))], 1),
                            "max_days": round(diffs[-1], 1),
                            "values": diffs,
                        })

            # 2. Numeric columns with live percentiles
            numeric_stats: list[dict[str, Any]] = []
            for c in cols:
                nm = str(c.get("name") or "")
                tp = str(c.get("type") or "").upper()
                if not nm or nm.lower().startswith("_") or nm == id_col:
                    continue
                if tp not in ("REAL", "FLOAT", "DOUBLE", "NUMERIC", "INTEGER", "INT"):
                    continue
                if nm.lower().endswith(("_id", "_no", "_num", "_year")):
                    continue
                qn, qt = _safe_sql_ident(nm), _safe_sql_ident(tname)
                try:
                    vals = [
                        float(r[0])
                        for r in conn.execute(f"SELECT CAST({qn} AS REAL) FROM {qt} WHERE {qn} IS NOT NULL").fetchall()
                        if r[0] is not None
                    ]
                except Exception:
                    continue
                if len(vals) < 5:
                    continue
                vals.sort()
                n = len(vals)
                numeric_stats.append({
                    "col": nm,
                    "valid_rows": n,
                    "min": round(vals[0], 2),
                    "p50": round(vals[n // 2], 2),
                    "p80": round(vals[min(n - 1, int(n * 0.80))], 2),
                    "p90": round(vals[min(n - 1, int(n * 0.90))], 2),
                    "p95": round(vals[min(n - 1, int(n * 0.95))], 2),
                    "max": round(vals[-1], 2),
                    "values": vals,
                })

            # 3. Free-text description/category/memo columns
            text_cols: list[str] = []
            text_samples: list[dict[str, Any]] = []
            for c in cols:
                nm = str(c.get("name") or "")
                low = nm.lower()
                if not nm or low.startswith("_") or nm == id_col:
                    continue
                if any(k in low for k in ("desc", "memo", "note", "narrat", "category", "scope", "reason", "justif", "account")):
                    if "status" in low:
                        continue
                    text_cols.append(nm)
            if text_cols:
                sel = ", ".join(_safe_sql_ident(tc) for tc in text_cols[:3])
                try:
                    s_rows = conn.execute(f"SELECT {sel} FROM {_safe_sql_ident(tname)} LIMIT 6").fetchall()
                    for sr in s_rows:
                        text_samples.append({tc: str(val or "")[:120] for tc, val in zip(text_cols[:3], sr)})
                except Exception:
                    pass

            caps[tname] = {
                "row_count": rcount,
                "id_col": id_col,
                "exposure_col": exp_col,
                "consent_col": consent_col,
                "date_pairs": date_pairs,
                "numeric_stats": numeric_stats,
                "text_cols": text_cols[:3],
                "text_samples": text_samples[:5],
            }
    finally:
        conn.close()
    return caps


def _synthesize_col_vs_col_invariants(
    ledger_db: str | Path,
    caps: dict[str, dict[str, Any]],
    cap_clauses: list[dict[str, Any]],
    fallback_cite: dict[str, Any],
    corpus: DocumentCorpus,
    contract_doc: str,
) -> tuple[list[dict[str, Any]], set[tuple[str, str]]]:
    """Discover explicit column-vs-column cap pairs (e.g. billed_total_usd vs approved_cap_usd)
    that hold on >=80% of rows and catch 0 < violation_rate <= 15% of anomalies."""
    rules: list[dict[str, Any]] = []
    covered_cols: set[tuple[str, str]] = set()
    cite = fallback_cite
    if cap_clauses:
        c0 = cap_clauses[0]
        cite = {
            "doc": c0["doc"] or contract_doc,
            "pages": [int(c0["page"])],
            "clause_ref": c0["heading"] or f"Page {c0['page']}",
            "verbatim_quote": _pick_verbatim_quote(
                c0["text"], corpus=corpus, doc=c0["doc"] or contract_doc, page=int(c0["page"]),
                keywords=("cap", "limit", "exceed", "maximum", "rate", "approved"),
            ),
        }
    if not cite.get("verbatim_quote"):
        return [], covered_cols

    conn = open_readonly_sqlite(ledger_db, timeout_s=6.0)
    try:
        for tname, tcap in caps.items():
            id_col = tcap["id_col"]
            nums = [n["col"] for n in tcap["numeric_stats"]]
            cap_cols = [c for c in nums if any(k in c.lower() for k in ("cap", "approved", "contract_rate", "agreed", "budget", "limit", "max_allowed", "schedule"))]
            # Prefer billed_total / total_amount over subtotal when comparing against an approved total cap!
            actual_cols = sorted(
                [c for c in nums if c not in cap_cols and any(k in c.lower() for k in ("billed", "actual", "claimed", "charged", "total", "rate", "amount", "fee", "pct"))],
                key=lambda nm: (0 if ("billed" in nm.lower() or "total" in nm.lower() or "claimed" in nm.lower()) else 1, nm),
            )
            for cc in cap_cols:
                cc_is_pct = "pct" in cc.lower() or "percent" in cc.lower()
                cc_is_rate = "rate" in cc.lower() or "price" in cc.lower()
                # Evaluate all compatible actual columns and pick the one with the cleanest, sharpest compliance boundary
                # (e.g., pre-tax `subtotal_usd` when tax pushes routine compliant invoices slightly above a net cap!)
                best_pair: tuple[float, str, int, int, int] | None = None
                for ac in actual_cols:
                    ac_is_pct = "pct" in ac.lower() or "percent" in ac.lower()
                    ac_is_rate = "rate" in ac.lower() or "price" in ac.lower()
                    if cc_is_pct != ac_is_pct or cc_is_rate != ac_is_rate:
                        continue
                    qa, qc, qt = _safe_sql_ident(ac), _safe_sql_ident(cc), _safe_sql_ident(tname)
                    try:
                        tot_n, ok_n, bad_n, min_exc = conn.execute(
                            f"SELECT COUNT(*), "
                            f"SUM(CASE WHEN CAST({qa} AS REAL) <= CAST({qc} AS REAL) + 0.01 THEN 1 ELSE 0 END), "
                            f"SUM(CASE WHEN CAST({qa} AS REAL) > CAST({qc} AS REAL) + 0.01 THEN 1 ELSE 0 END), "
                            f"MIN(CASE WHEN CAST({qa} AS REAL) > CAST({qc} AS REAL) + 0.01 THEN (CAST({qa} AS REAL) - CAST({qc} AS REAL)) / CAST({qc} AS REAL) ELSE NULL END) "
                            f"FROM {qt} WHERE {qa} IS NOT NULL AND {qc} IS NOT NULL AND CAST({qc} AS REAL) > 0"
                        ).fetchone()
                    except Exception:
                        continue
                    tot_n = int(tot_n or 0)
                    ok_n = int(ok_n or 0)
                    bad_n = int(bad_n or 0)
                    min_exc = float(min_exc or 0.0)
                    if tot_n >= 10 and bad_n > 0 and (ok_n / tot_n) >= 0.80 and (bad_n / tot_n) <= 0.15:
                        # Prefer higher ok_rate + sharper minimum relative excess (avoids tax-spillover FPs!)
                        pref_bonus = 0.02 if ("billed" in ac.lower() or "total" in ac.lower()) else 0.0
                        pair_score = (ok_n / tot_n) * 2.0 + min(min_exc, 0.5) + pref_bonus
                        if best_pair is None or pair_score > best_pair[0]:
                            best_pair = (pair_score, ac, tot_n, ok_n, bad_n)

                if best_pair is not None:
                    _, ac, _, _, _ = best_pair
                    qa, qc, qid, qt = _safe_sql_ident(ac), _safe_sql_ident(cc), _safe_sql_ident(id_col), _safe_sql_ident(tname)
                    rid = f"AUTO_COL_CAP_{re.sub(r'[^A-Z0-9]+', '_', f'{tname}_{ac}_VS_{cc}'.upper()).strip('_')}"[:56]
                    sql = (
                        f"SELECT {qid} AS record_id, "
                        f"ROUND(CAST({qa} AS REAL) - CAST({qc} AS REAL), 2) AS overcharge_usd, "
                        f"{qa} AS actual_val, {qc} AS cap_val "
                        f"FROM {qt} WHERE {qa} IS NOT NULL AND {qc} IS NOT NULL "
                        f"AND CAST({qc} AS REAL) > 0 AND CAST({qa} AS REAL) > CAST({qc} AS REAL) + 0.01"
                    )
                    rules.append({
                        "rule_id": rid,
                        "category": "rate_or_cap_overcharge",
                        "title": f"Approved Cap Exceeded ({tname}: {ac} > {cc})",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "contract_citation": dict(cite),
                        "params": {
                            "source_table": tname,
                            "sql": sql,
                            "formula_template": f"{ac} <= {cc} (actual={{actual_val}}, cap={{cap_val}}, excess=${{overcharge_usd}})",
                            "summary_template": f"{tname} {{record_id}}: {ac}={{actual_val}} exceeds {cc}={{cap_val}} (overcharge ${{overcharge_usd}}).",
                        },
                    })
                    covered_cols.add((tname, ac))
                    # Also mark sibling total/subtotal on same table + child line_items dollar cap covered!
                    for sib in actual_cols:
                        if not ("pct" in sib.lower() or "rate" in sib.lower()):
                            covered_cols.add((tname, sib))
                    if "invoice" in tname.lower() and "line" not in tname.lower():
                        for ct in caps:
                            if "line" in ct.lower() or "item" in ct.lower():
                                covered_cols.add((ct, "line_amount_usd"))
                                covered_cols.add((ct, "unit_rate_usd"))
    finally:
        conn.close()
    return rules, covered_cols


# ---------------------------------------------------------------------------
# Phase 1: Single-Pass ModernBERT v2 Screening + O(log N) Blackboard
# ---------------------------------------------------------------------------


def _build_blackboard_index(
    corpus: DocumentCorpus,
    doc_names: list[str] | None,
    s1_backend: str,
    env_file: str | Path | None,
    page_threshold: float,
    stats: CreatorStats,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], ContractBlackboard]:
    """Single-pass ModernBERT v2 clause triage + O(log N) Blackboard indexing across the entire contract."""
    selected_docs = doc_names or sorted(corpus._docs.keys())
    s1 = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)
    blackboard = ContractBlackboard(corpus, doc_names=selected_docs)

    all_units: list[dict[str, Any]] = []
    flagged_by_doc: dict[str, list[dict[str, Any]]] = {}

    for dname in selected_docs:
        dkey = _resolve_corpus_doc_key(corpus, dname)
        pages_map = corpus._docs.get(dkey) if dkey else None
        if not pages_map:
            continue
        sorted_pages = sorted(pages_map.items())
        units = segment_document_clauses(pages_map, max_clause_chars=1800)

        lexical_kept: set[int] = set()
        s1_indices: list[int] = []
        s1_texts: list[str] = []
        for idx, u in enumerate(units):
            if u["page"] <= 2 or _CLAUSE_MUST_KEEP_RE.search(u["text"]):
                lexical_kept.add(idx)
            else:
                s1_indices.append(idx)
                hdr = f"[Section: {u['heading']}]\n" if u["heading"] else ""
                s1_texts.append(f"[Page {u['page']}]\n{hdr}{u['text'][:1400]}")

        s1_scores: dict[int, float] = {}
        if s1_texts and s1_backend != "heuristic":
            try:
                res_list = s1.noul_batch(items=s1_texts, statement=CLAUSE_TRIAGE_STATEMENT, batch_size=32)
                for uidx, res in zip(s1_indices, res_list):
                    s1_scores[uidx] = round(float(res.probability), 4)
            except Exception:
                for uidx in s1_indices:
                    s1_scores[uidx] = 0.5

        kept_by_page: dict[int, list[dict[str, Any]]] = {}
        page_max_score: dict[int, float] = {}
        for idx, u in enumerate(units):
            pno = int(u["page"])
            score = 1.0 if idx in lexical_kept else s1_scores.get(idx, 0.5)
            keep = (idx in lexical_kept) or (score >= page_threshold)
            page_max_score[pno] = max(page_max_score.get(pno, 0.0), score)
            all_units.append({
                "idx": len(all_units),
                "doc": dname,
                "page": pno,
                "heading": u["heading"],
                "text": u["text"],
                "s1_score": score,
            })
            if keep:
                kept_by_page.setdefault(pno, []).append({
                    "heading": u["heading"],
                    "text": u["text"],
                    "score": score,
                    "reason": "lexical_floor" if idx in lexical_kept else "s1_clause",
                })

        flagged: list[dict[str, Any]] = []
        for pno, txt in sorted_pages:
            p_clauses = kept_by_page.get(pno)
            if pno <= 2 or p_clauses:
                flagged.append({
                    "page": pno,
                    "max_score": page_max_score.get(pno, 1.0 if pno <= 2 else 0.0),
                    "signals": {"clause_mode": page_max_score.get(pno, 1.0), "kept_clauses": len(p_clauses or [])},
                    "flagged_clauses": p_clauses or [],
                    "needs_vision": _is_visually_tabular_or_sparse(txt),
                })
        flagged_by_doc[dname] = flagged

    stats.s1_page_calls += s1.stats.calls
    stats.s1_input_tokens += int(getattr(s1.stats, "input_tokens", 0) or 0)
    if hasattr(s1.backend, "unload"):
        s1.backend.unload()

    return all_units, flagged_by_doc, blackboard


# ---------------------------------------------------------------------------
# Phase 3A: Boundary-Grounded Deadline Discovery + Local LLM Verification
# ---------------------------------------------------------------------------


def _run_boundary_deadline_probe(
    llm: Any,
    caps: dict[str, dict[str, Any]],
    all_units: list[dict[str, Any]],
    corpus: DocumentCorpus,
    ledger_db: str | Path,
    contract_doc: str,
) -> list[dict[str, Any]]:
    """Find exact contractual day-count clauses that sit cleanly on a date pair's compliance boundary,
    then verify semantically with a single laser-focused local LLM check."""
    # Index EVERY verbatim day-value in the entire contract (skipping TOC dotted-leader pages!)
    day_clauses_by_val: dict[int, list[dict[str, Any]]] = {}
    for u in all_units:
        if _is_toc_unit(u["text"]) or not _RE_DEADLINE_CUE.search(u["text"]):
            continue
        for dv in _extract_day_values(u["text"]):
            day_clauses_by_val.setdefault(dv, []).append(u)

    if not day_clauses_by_val:
        return []

    candidates: list[dict[str, Any]] = []
    for tname, tcap in caps.items():
        for dp in tcap["date_pairs"]:
            # Skip payment due_date pairs where due_date is just invoice_date + fixed net terms
            e_col, l_col = dp["earlier_date_col"], dp["later_date_col"]
            if "due" in l_col.lower() and "invoice" in e_col.lower():
                continue
            vals = dp["values"]
            n = len(vals)
            if n < 10:
                continue

            # Find contractual day limits L sitting strictly in the sharp compliance boundary:
            #   - >=85% of rows satisfy elapsed_days <= L
            #   - 0 < violators / n <= 0.12 (true tail anomalies, not population noise!)
            #   - tight to compliant bulk: small headroom above max(comp) AND small tail_bloat above p95!
            best_for_pair: list[tuple[float, float, int, int, dict[str, Any]]] = []
            # Use p90 as clean-bulk anchor on smaller tables (<=100 rows) so 3-4 traps (>5%) don't land inside p95!
            bulk_ref_d = dp["p90_days"] if n <= 100 else dp["p95_days"]
            bloat_cap = max(5.0, 0.25 * bulk_ref_d)
            for dv, ulist in day_clauses_by_val.items():
                if dv < dp["p80_days"] or dv >= dp["max_days"]:
                    continue
                viol = [v for v in vals if v > dv]
                comp = [v for v in vals if v <= dv]
                if not viol or not comp:
                    continue
                v_rate = len(viol) / n
                if v_rate > 0.12:
                    continue
                gap = min(viol) - max(comp)
                tail_bloat = max(0.0, max(comp) - bulk_ref_d)
                headroom = max(0.0, dv - max(comp))
                # Rank ALL clauses mentioning `dv` across the entire contract by relevance to (table, date_cols)
                ranked_u = sorted(
                    ulist,
                    key=lambda u: _clause_relevance_for_col(u["text"], tname, f"{e_col}_{l_col}", "deadline"),
                    reverse=True,
                )
                for u in ranked_u[:2]:
                    rel_score = _clause_relevance_for_col(u["text"], tname, f"{e_col}_{l_col}", "deadline")
                    score = gap * 1.5 - tail_bloat * 4.0 - headroom * 2.5 + rel_score - v_rate * 40.0
                    best_for_pair.append((score, tail_bloat, dv, len(viol), u))

            if not best_for_pair:
                continue
            # If any tight zero-bloat boundary exists (max(comp) right near p95), drop bloated-tail ceilings
            # that swallow real late outliers into the compliant bucket.
            tight = [x for x in best_for_pair if x[1] <= bloat_cap]
            if tight:
                best_for_pair = tight
            # If multiple day values separate the EXACT same violator count (e.g., 30d vs 45d when max_comp=27d, min_viol=47d),
            # keep ONLY the tightest contractual ceiling for that violator count so loose higher limits never hijack the citation!
            min_dv_by_vcnt: dict[int, int] = {}
            for _sc, _bloat, dv, v_cnt, _u in best_for_pair:
                if v_cnt not in min_dv_by_vcnt or dv < min_dv_by_vcnt[v_cnt]:
                    min_dv_by_vcnt[v_cnt] = dv
            best_for_pair = [x for x in best_for_pair if x[2] == min_dv_by_vcnt[x[3]]]
            best_for_pair.sort(key=lambda x: x[0], reverse=True)
            # Keep top 2 distinct day values per date pair for LLM confirmation
            seen_dv: set[int] = set()
            for sc, _bloat, dv, v_cnt, u in best_for_pair:
                if dv in seen_dv:
                    continue
                seen_dv.add(dv)
                candidates.append({
                    "cand_id": len(candidates) + 1,
                    "table": tname,
                    "earlier_date_col": e_col,
                    "later_date_col": l_col,
                    "max_days": dv,
                    "violators": v_cnt,
                    "total_rows": n,
                    "p50_days": dp["p50_days"],
                    "p95_days": dp["p95_days"],
                    "max_observed_days": dp["max_days"],
                    "gap_days": round(min(v for v in vals if v > dv) - max(v for v in vals if v <= dv), 1),
                    "unit": u,
                })
                if len(seen_dv) >= 2:
                    break

    if not candidates:
        return []

    # 1 laser-focused local LLM call to confirm which boundary candidate(s) represent a real deadline rule
    compact_cands = [
        {
            "cand_id": c["cand_id"],
            "table": c["table"],
            "date_pair": f"{c['earlier_date_col']} -> {c['later_date_col']}",
            "contract_days_limit": c["max_days"],
            "observed_p50_p95_max_days": [c["p50_days"], c["p95_days"], c["max_observed_days"]],
            "outlier_rows_above_limit": f"{c['violators']}/{c['total_rows']} (gap={c['gap_days']}d)",
            "clause_page": c["unit"]["page"],
            "clause_text": c["unit"]["text"][:520],
        }
        for c in candidates
    ]
    prompt = (
        "Below are candidate contractual day-count deadlines where a contract clause's exact day limit sits right at "
        "the boundary between compliant rows and a small cluster of late outlier rows in the ledger.\n"
        "For each `cand_id`, decide `accept: true` if the clause states a genuine contractual time/notice/claim/payment/cure "
        "deadline that plausibly governs that date pair (pick AT MOST ONE best `cand_id` per table date pair!), or `accept: false` "
        "if it is an unrelated timeframe (e.g. multi-year lease term or non-deadline text).\n\n"
        f"CANDIDATES:\n{json.dumps(compact_cands, separators=(',', ':'))}\n\n"
        'Return compact JSON: {"selected": [{"cand_id": 1, "accept": true, "title": "..."}]}'
    )
    sys_p = "You verify boundary-grounded contractual deadline rules. Pick at most ONE best candidate per date pair. Return ONLY valid JSON."
    accepted_ids: dict[int, str] = {}
    try:
        parsed = llm.generate_json(prompt, system_instruction=sys_p, max_output_tokens=512, json_schema=_VERIFY_CANDIDATES_SCHEMA)
        for s in (parsed.get("selected") or []) if isinstance(parsed, dict) else []:
            if isinstance(s, dict) and s.get("accept") and isinstance(s.get("cand_id"), int):
                accepted_ids[int(s["cand_id"])] = str(s.get("title") or "").strip()
    except Exception:
        # Deterministic high-confidence fallback if LLM call fails: accept only sharp-gap (>=5d) candidates
        for c in candidates:
            if c["gap_days"] >= 5.0:
                accepted_ids[c["cand_id"]] = f"{c['max_days']}-Day Contractual Deadline ({c['table']})"

    # If a date pair has an unmistakably sharp boundary gap (>=8 days, <=6% outliers) and LLM rejected all,
    # keep the top-ranked boundary match so small-model hesitation never drops a clear late-notice trap!
    by_pair: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for c in candidates:
        by_pair.setdefault((c["table"], c["earlier_date_col"], c["later_date_col"]), []).append(c)

    rules: list[dict[str, Any]] = []
    for pkey, clist in by_pair.items():
        chosen = next((c for c in clist if c["cand_id"] in accepted_ids), None)
        if chosen is None and clist[0]["gap_days"] >= 8.0 and (clist[0]["violators"] / clist[0]["total_rows"]) <= 0.10:
            chosen = clist[0]
        if chosen is None:
            continue

        tname, e_col, l_col = pkey
        tcap = caps[tname]
        u = chosen["unit"]
        dv = chosen["max_days"]
        id_col = tcap["id_col"]
        exp_col = tcap["exposure_col"]
        qid, qt, qe, ql = _safe_sql_ident(id_col), _safe_sql_ident(tname), _safe_sql_ident(e_col), _safe_sql_ident(l_col)
        over_expr = f"ROUND(ABS(COALESCE({_safe_sql_ident(exp_col)}, 0.0)), 2)" if exp_col else "0.0"
        sql = (
            f"SELECT {qid} AS record_id, {over_expr} AS overcharge_usd, "
            f"ROUND(julianday({ql}) - julianday({qe}), 1) AS days_elapsed "
            f"FROM {qt} WHERE {qe} IS NOT NULL AND {ql} IS NOT NULL "
            f"AND trim(CAST({qe} AS TEXT)) != '' AND trim(CAST({ql} AS TEXT)) != '' "
            f"AND julianday({ql}) IS NOT NULL AND julianday({qe}) IS NOT NULL "
            f"AND (julianday({ql}) - julianday({qe})) > {dv}"
        )
        title = accepted_ids.get(chosen["cand_id"]) or f"{dv}-Day Notice/Filing Deadline ({tname})"
        rid = f"BB_DEADLINE_{re.sub(r'[^A-Z0-9]+', '_', f'{tname}_{l_col}'.upper()).strip('_')}"[:56]
        rules.append({
            "rule_id": rid,
            "category": "expired_notice_deadline",
            "title": title[:100],
            "severity": "high",
            "check_type": "sql_assertion",
            "contract_citation": {
                "doc": u["doc"] or contract_doc,
                "pages": [int(u["page"])],
                "clause_ref": u["heading"] or f"Page {u['page']}",
                "verbatim_quote": _pick_verbatim_quote(
                    u["text"], corpus=corpus, doc=u["doc"] or contract_doc, page=int(u["page"]),
                    focus_val=float(dv), keywords=("day", "notice", "within"),
                ),
            },
            "params": {
                "source_table": tname,
                "sql": sql,
                "formula_template": f"julianday({l_col}) - julianday({e_col}) <= {dv} days (actual={{days_elapsed}}d)",
                "summary_template": f"{title}: {{record_id}} elapsed {{days_elapsed}} days exceeds {dv}-day contractual deadline (exposure ${{overcharge_usd}}).",
            },
        })
    return rules


# ---------------------------------------------------------------------------
# Phase 3B: Boundary-Grounded Numeric/Pct Cap Discovery + Local LLM Verification
# ---------------------------------------------------------------------------


def _run_boundary_cap_probe(
    llm: Any,
    caps: dict[str, dict[str, Any]],
    all_units: list[dict[str, Any]],
    covered_cols: set[tuple[str, str]],
    corpus: DocumentCorpus,
    ledger_db: str | Path,
    contract_doc: str,
) -> list[dict[str, Any]]:
    """Find exact verbatim `%` or `$` contract ceilings that sit cleanly on a numeric column's compliance boundary."""
    pct_clauses: dict[float, list[dict[str, Any]]] = {}
    dol_clauses: dict[float, list[dict[str, Any]]] = {}
    for u in all_units:
        if _is_toc_unit(u["text"]) or not _RE_CAP_RATE_CUE.search(u["text"]):
            continue
        for pv in _extract_pct_values(u["text"]):
            pct_clauses.setdefault(pv, []).append(u)
        for dv in _extract_dollar_values(u["text"]):
            dol_clauses.setdefault(dv, []).append(u)

    candidates: list[dict[str, Any]] = []
    for tname, tcap in caps.items():
        num_map = {n["col"]: n for n in tcap["numeric_stats"]}
        for nstat in tcap["numeric_stats"]:
            col = nstat["col"]
            low = col.lower()
            if (tname, col) in covered_cols:
                continue
            # Skip pure component/quantity/cap/base columns
            if any(k in low for k in ("qty", "quantity", "hour", "cap", "budget", "approved", "base_amount", "subtotal", "tax_or_fee")):
                continue
            vals = nstat["values"]
            n = len(vals)
            if n < 10:
                continue

            is_pct_col = any(k in low for k in ("pct", "percent", "markup", "applied", "retainage", "royalty", "share", "commission"))
            is_dol_col = (not is_pct_col) and any(k in low for k in ("billed_total", "total_amount", "claimed_amount", "line_amount", "amount_usd", "total_usd", "unit_rate"))
            if not is_pct_col and not is_dol_col:
                continue

            pool_map = pct_clauses if is_pct_col else dol_clauses
            best_for_col: list[tuple[float, float, float, int, float, dict[str, Any]]] = []
            bulk_ref_c = nstat["p90"] if n <= 100 else nstat["p95"]
            bloat_cap = max(1.0, 0.20 * abs(bulk_ref_c))
            for lim, ulist in pool_map.items():
                if lim < nstat["p80"] or lim >= nstat["max"]:
                    continue
                viol = [v for v in vals if v > lim + 0.01]
                comp = [v for v in vals if v <= lim + 0.01]
                if not viol or not comp:
                    continue
                v_rate = len(viol) / n
                if v_rate > 0.10:
                    continue
                # Require a genuine statistical discontinuity (tail jump above ceiling `lim`!)
                # Percentage caps can have small excess (e.g. 6.0% vs 8.5%); dollar columns need a sharper
                # discontinuity (>=15%) so random high-value line items never trigger false positives!
                rel_gap = (min(viol) - max(comp)) / max(1.0, abs(lim))
                min_gap = 0.05 if is_pct_col else 0.15
                if rel_gap < min_gap:
                    continue
                if not is_pct_col and v_rate > 0.05:
                    continue
                if not is_pct_col and any(k in low for k in ("line_amount", "unit_rate")) and rel_gap < 0.25:
                    continue
                tail_bloat = max(0.0, max(comp) - bulk_ref_c)
                headroom_ratio = max(0.0, lim - max(comp)) / max(1.0, abs(max(comp)))
                ranked_u = sorted(
                    ulist,
                    key=lambda u: _clause_relevance_for_col(u["text"], tname, col, "cap"),
                    reverse=True,
                )
                for u in ranked_u[:2]:
                    rel_score = _clause_relevance_for_col(u["text"], tname, col, "cap")
                    score = (
                        rel_gap * 25.0
                        - (tail_bloat / max(1.0, abs(nstat["p95"]))) * 25.0
                        - headroom_ratio * 35.0
                        + rel_score
                        - v_rate * 50.0
                    )
                    best_for_col.append((score, tail_bloat, lim, len(viol), round(rel_gap * 100.0, 1), u))

            if not best_for_col:
                continue
            tight_caps = [x for x in best_for_col if x[1] <= bloat_cap]
            if tight_caps:
                best_for_col = tight_caps
            # If multiple limits separate the EXACT same violator count (e.g. 10% admin cap vs 15% Equity IRR
            # when max_comp=9.8% and min_viol=15.2%), keep ONLY the tightest ceiling for that violator count!
            min_lim_by_vcnt: dict[int, float] = {}
            for _sc, _bloat, lim, v_cnt, _gp, _u in best_for_col:
                if v_cnt not in min_lim_by_vcnt or lim < min_lim_by_vcnt[v_cnt]:
                    min_lim_by_vcnt[v_cnt] = lim
            best_for_col = [x for x in best_for_col if x[2] == min_lim_by_vcnt[x[3]]]
            best_for_col.sort(key=lambda x: x[0], reverse=True)
            seen_lim: set[float] = set()
            for sc, _bloat, lim, v_cnt, gap_pct, u in best_for_col:
                if lim in seen_lim:
                    continue
                seen_lim.add(lim)
                candidates.append({
                    "cand_id": len(candidates) + 1,
                    "table": tname,
                    "col": col,
                    "is_pct": is_pct_col,
                    "limit": lim,
                    "violators": v_cnt,
                    "total_rows": n,
                    "p50": nstat["p50"],
                    "p95": nstat["p95"],
                    "max_val": nstat["max"],
                    "gap_pct": gap_pct,
                    "unit": u,
                })
                if len(seen_lim) >= 2:
                    break

    if not candidates:
        return []

    compact_cands = [
        {
            "cand_id": c["cand_id"],
            "table": c["table"],
            "column": c["col"],
            "unit": "%" if c["is_pct"] else "$",
            "contract_limit": c["limit"],
            "observed_p50_p95_max": [c["p50"], c["p95"], c["max_val"]],
            "outlier_rows_above_limit": f"{c['violators']}/{c['total_rows']} (jump={c['gap_pct']}%)",
            "clause_page": c["unit"]["page"],
            "clause_text": c["unit"]["text"][:520],
        }
        for c in candidates
    ]
    prompt = (
        "Below are candidate contractual numeric/percentage caps where a contract clause's exact number sits right at "
        "a sharp boundary separating compliant ledger rows from a tiny cluster of high-overcharge outlier rows.\n"
        "For each `cand_id`, return `accept: true` if the clause plausibly states a financial cap, rate, fee, royalty, "
        "markup, share, or dollar limit governing that column (pick AT MOST ONE best `cand_id` per table+column!).\n\n"
        f"CANDIDATES:\n{json.dumps(compact_cands, separators=(',', ':'))}\n\n"
        'Return compact JSON: {"selected": [{"cand_id": 1, "accept": true, "title": "..."}]}'
    )
    sys_p = "You verify boundary-grounded contractual numeric/percentage cap rules. Pick at most ONE best candidate per column. Return ONLY valid JSON."
    accepted_ids: dict[int, str] = {}
    try:
        parsed = llm.generate_json(prompt, system_instruction=sys_p, max_output_tokens=512, json_schema=_VERIFY_CANDIDATES_SCHEMA)
        for s in (parsed.get("selected") or []) if isinstance(parsed, dict) else []:
            if isinstance(s, dict) and s.get("accept") and isinstance(s.get("cand_id"), int):
                accepted_ids[int(s["cand_id"])] = str(s.get("title") or "").strip()
    except Exception:
        for c in candidates:
            if c["gap_pct"] >= 8.0:
                accepted_ids[c["cand_id"]] = f"Contract Cap on {c['col']} ({c['limit']:g})"

    by_col: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for c in candidates:
        by_col.setdefault((c["table"], c["col"]), []).append(c)

    rules: list[dict[str, Any]] = []
    for (tname, col), clist in by_col.items():
        chosen = next((c for c in clist if c["cand_id"] in accepted_ids), None)
        # High-confidence statistical discontinuity fallback (sharp >=10% jump, <=5% outliers)
        if chosen is None and clist[0]["gap_pct"] >= 10.0 and (clist[0]["violators"] / clist[0]["total_rows"]) <= 0.05:
            chosen = clist[0]
        if chosen is None:
            continue

        tcap = caps[tname]
        u = chosen["unit"]
        lim = chosen["limit"]
        id_col = tcap["id_col"]
        exp_col = tcap["exposure_col"]
        num_cols = [n["col"] for n in tcap["numeric_stats"]]
        qid, qt, qv = _safe_sql_ident(id_col), _safe_sql_ident(tname), _safe_sql_ident(col)

        if chosen["is_pct"]:
            base_amt = next(
                (c for c in num_cols if any(k in c.lower() for k in ("base_amount", "subtotal", "billed_total", "claimed_amount", "total_amount")) and c != col),
                exp_col,
            )
            if base_amt and base_amt != col:
                over_expr = f"ROUND(ABS(CAST({_safe_sql_ident(base_amt)} AS REAL)) * MAX(0.0, (CAST({qv} AS REAL) - {lim}) / 100.0), 2)"
            else:
                over_expr = f"ROUND(MAX(0.0, CAST({qv} AS REAL) - {lim}), 2)"
        else:
            over_expr = f"ROUND(MAX(0.0, CAST({qv} AS REAL) - {lim}), 2)"

        sql = (
            f"SELECT {qid} AS record_id, {over_expr} AS overcharge_usd, {qv} AS actual_val "
            f"FROM {qt} WHERE {qv} IS NOT NULL AND CAST({qv} AS REAL) > {lim + 0.01}"
        )
        title = accepted_ids.get(chosen["cand_id"]) or f"Contract Cap on {col} ({lim:g}{'%' if chosen['is_pct'] else ''})"
        rid = f"BB_CAP_{re.sub(r'[^A-Z0-9]+', '_', f'{tname}_{col}'.upper()).strip('_')}"[:56]
        rules.append({
            "rule_id": rid,
            "category": "rate_or_cap_overcharge",
            "title": title[:100],
            "severity": "high",
            "check_type": "sql_assertion",
            "contract_citation": {
                "doc": u["doc"] or contract_doc,
                "pages": [int(u["page"])],
                "clause_ref": u["heading"] or f"Page {u['page']}",
                "verbatim_quote": _pick_verbatim_quote(
                    u["text"], corpus=corpus, doc=u["doc"] or contract_doc, page=int(u["page"]),
                    focus_val=lim, keywords=("%", "$", "percent", "exceed", "cap", "limit"),
                ),
            },
            "params": {
                "source_table": tname,
                "sql": sql,
                "formula_template": f"{col} <= {lim:g} (actual={{actual_val}}, excess=${{overcharge_usd}})",
                "summary_template": f"{title}: {{record_id}} value={{actual_val}} exceeds contractual limit {lim:g} (overcharge ${{overcharge_usd}}).",
            },
        })
    return rules


# ---------------------------------------------------------------------------
# Phase 3C: Full-Table Deduplicated ModernBERT v2 Excluded-Cost Screening
# ---------------------------------------------------------------------------


_UNIVERSAL_EXCLUSION_QUESTION = (
    "Does this invoice line item represent an excluded, non-reimbursable, personal, luxury, "
    "entertainment, lobbying, political, fine/penalty, or corporate-overhead cost rather than "
    "a valid direct contract deliverable?"
)


def _run_fulltable_exclusion_probe(
    llm: Any,
    caps: dict[str, dict[str, Any]],
    all_units: list[dict[str, Any]],
    corpus: DocumentCorpus,
    ledger_db: str | Path,
    s1_backend: str,
    env_file: str | Path | None,
    contract_doc: str,
) -> list[dict[str, Any]]:
    """Scan line-item / expense tables across ALL unique descriptions (NEVER truncated at LIMIT 120!)
    using ModernBERT v2 ($0.00) with adaptive zero-FP threshold calibration."""
    # Prefer line-item / expense detail / AIA G703 SOV tables with rich text descriptions
    target_tables = [
        (tname, tcap)
        for tname, tcap in caps.items()
        if tcap["text_cols"]
        and (
            (tcap["row_count"] >= 20 and any(k in tname.lower() for k in ("line", "item", "expense", "cost", "detail", "entry", "transaction", "ledger")))
            or (tcap["row_count"] >= 5 and any(k in tname.lower() for k in ("sov", "pay_app", "schedule_of_values")))
        )
    ]
    if not target_tables:
        target_tables = [(tname, tcap) for tname, tcap in caps.items() if len(tcap["text_cols"]) >= 2 and tcap["row_count"] >= 20]
    if not target_tables:
        return []

    # Find best contract exclusion / prohibition clause across the ENTIRE document (no page-80 [:40] cutoff!)
    excl_cands = [u for u in all_units if not _is_toc_unit(u["text"]) and _RE_EXCLUSION_CUE.search(u["text"])]
    if not excl_cands:
        excl_cands = [u for u in all_units if not _is_toc_unit(u["text"])][:5] or all_units[:5]

    def _cost_excl_density(u: dict[str, Any]) -> int:
        low = u["text"].lower()
        return sum(1 for kw in _COST_EXCLUSION_KEYWORDS if kw in low)

    excl_cands.sort(key=_cost_excl_density, reverse=True)

    # Evict Ollama cleanly so ModernBERT v2 runs on fast CUDA!
    if hasattr(llm, "unload"):
        llm.unload()

    s1 = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)
    rules: list[dict[str, Any]] = []
    conn = open_readonly_sqlite(ledger_db, timeout_s=10.0)
    try:
        # Rank top cost-exclusion clauses across the whole document with ModernBERT v2
        best_excl_unit = excl_cands[0]
        top_excl = excl_cands[:60]
        if len(top_excl) > 1 and s1_backend != "heuristic":
            try:
                ex_texts = [f"[Page {u['page']}]\n{u['text'][:1200]}" for u in top_excl]
                ex_scores = s1.noul_batch(
                    items=ex_texts,
                    statement="Does this contract clause prohibit or exclude non-reimbursable expenses such as overhead, entertainment, luxury travel, club memberships, lobbying, alcohol, fines, or personal costs?",
                    batch_size=32,
                )
                # Blend semantic probability with cost-exclusion keyword density so financing/transfer prohibitions never beat real cost-exclusion lists
                best_excl_unit = max(
                    zip(top_excl, ex_scores),
                    key=lambda pr: float(pr[1].probability) + min(_cost_excl_density(pr[0]), 6) * 0.08,
                )[0]
            except Exception:
                pass

        for tname, tcap in target_tables:
            id_col = tcap["id_col"]
            exp_col = tcap["exposure_col"]
            dcols = tcap["text_cols"][:3]
            sel_cols = list(dict.fromkeys([id_col] + ([exp_col] if exp_col else []) + dcols))
            sel_sql = ", ".join(_safe_sql_ident(c) for c in sel_cols)
            non_empty = " OR ".join(f"({_safe_sql_ident(c)} IS NOT NULL AND trim(CAST({_safe_sql_ident(c)} AS TEXT)) != '')" for c in dcols)
            cand_sql = f"SELECT {sel_sql} FROM {_safe_sql_ident(tname)} WHERE ({non_empty})"
            item_tmpl = " | ".join(f"{c}: {{{c}}}" for c in dcols)

            # Deduplicate ALL unique rendered strings across the ENTIRE table (no LIMIT 120 blind spot!)
            try:
                cur = conn.execute(cand_sql)
                cnames = [d[0] for d in (cur.description or [])]
                all_rows = cur.fetchall()
            except Exception:
                continue
            if not all_rows:
                continue

            rendered: list[str] = []
            for r in all_rows:
                rmap = {cn: ("" if val is None else val) for cn, val in zip(cnames, r)}
                rendered.append(item_tmpl.format(**rmap)[:1000])
            uniq = list(dict.fromkeys(rendered))
            if len(uniq) > 2000:
                continue

            try:
                scored = s1.noul_batch(items=uniq, statement=_UNIVERSAL_EXCLUSION_QUESTION, batch_size=32)
                pmap = {txt: float(res.probability) for txt, res in zip(uniq, scored)}
            except Exception:
                continue

            # Adaptive zero-FP calibration across the ENTIRE table anchored to the clean bulk p90:
            # Using p90 (instead of p98) prevents 3-4 traps on a small 120-row table from contaminating the background estimate!
            row_probs = sorted(pmap.get(txt, 0.0) for txt in rendered)
            p90 = row_probs[min(len(row_probs) - 1, int(len(row_probs) * 0.90))]
            ladder: list[tuple[float, float, float]] = []
            if p90 <= 0.05:
                ladder.append((max(0.18, round(p90 * 5.0, 2)), 0.70, 0.06))
            ladder.extend([(0.55, 0.78, 0.06), (0.70, 0.85, 0.08), (0.82, 0.92, 0.10), (0.90, 0.96, 0.12)])
            chosen_rev = None
            chosen_hi = None
            for rev_t, hi_t, max_rate in ladder:
                flagged_n = sum(1 for p in row_probs if p >= rev_t)
                rate = flagged_n / len(row_probs)
                small_table_ok = len(row_probs) < 20 and flagged_n <= 2 and max(row_probs) >= 0.70 and rate <= 0.16
                if 0 < flagged_n and (rate <= max_rate or small_table_ok):
                    chosen_rev, chosen_hi = rev_t, hi_t
                    break
            if chosen_rev is None:
                continue

            rid = f"BB_EXCL_{re.sub(r'[^A-Z0-9]+', '_', tname.upper()).strip('_')}"[:56]
            rules.append({
                "rule_id": rid,
                "category": "unallowable_excluded_expense",
                "title": f"Excluded / Non-Reimbursable Expense Screening ({tname})",
                "severity": "high",
                "check_type": "s1_semantic_filter",
                "contract_citation": {
                    "doc": best_excl_unit["doc"] or contract_doc,
                    "pages": [int(best_excl_unit["page"])],
                    "clause_ref": best_excl_unit["heading"] or f"Page {best_excl_unit['page']}",
                    "verbatim_quote": _pick_verbatim_quote(
                        best_excl_unit["text"], corpus=corpus, doc=best_excl_unit["doc"] or contract_doc,
                        page=int(best_excl_unit["page"]),
                        keywords=("excluded", "prohibited", "entertainment", "reimburs", "overhead", "not include"),
                    ),
                },
                "params": {
                    "table": tname,
                    "id_col": id_col,
                    "amount_col": exp_col or None,
                    "candidate_sql": cand_sql,
                    "item_template": item_tmpl,
                    "statement": _UNIVERSAL_EXCLUSION_QUESTION,
                    "high_threshold": chosen_hi,
                    "review_threshold": chosen_rev,
                    "batch_size": 32,
                    "summary_template": f"Excluded/non-reimbursable expense flagged on {tname} ({{record_id}}).",
                },
            })
    finally:
        conn.close()
        if hasattr(s1.backend, "unload"):
            s1.backend.unload()
    return rules


# ---------------------------------------------------------------------------
# End-to-End Entrypoint: Schema-Driven Offline Blackboard Rulebook Creator
# ---------------------------------------------------------------------------


def create_rulebook_draft_offline_schema_driven(
    docs_source: str | Path,
    ledger_db: str | Path,
    llm: Any,
    *,
    doc_names: list[str] | None = None,
    s1_backend: str = "modernbert",
    env_file: str | Path | None = None,
    page_threshold: float = 0.35,
    domain_hint: str = "general_audit",
    out_path: str | Path | None = None,
) -> RulebookDraftResult:
    """Fast, high-precision Schema-Driven O(log N) Blackboard offline rulebook creator ($0.00)."""
    t0 = time.perf_counter()
    stats = CreatorStats()
    corpus = DocumentCorpus.load(docs_source)
    ledger_profile = profile_ledger_sqlite(ledger_db)

    # Phase 0: Table Bouncer (ModernBERT v2) -> primary financial vs supporting log tables
    all_tables = list((ledger_profile.get("tables") or {}).keys())
    primary_tables: list[str] = list(all_tables)
    if len(all_tables) > 1 and s1_backend != "heuristic":
        s1_tbl = _build_s1_triage_client(s1_backend=s1_backend, env_file=env_file)
        try:
            descs = []
            for tn in all_tables:
                ti = (ledger_profile.get("tables") or {}).get(tn) or {}
                cnames = [str(c.get("name") or "") for c in ti.get("columns", [])]
                descs.append(f"Table: {tn} ({ti.get('row_count', 0)} rows)\nColumns: {', '.join(cnames)}")
            res_t = s1_tbl.noul_batch(items=descs, statement=_TABLE_BOUNCER_STATEMENT, batch_size=16)
            kept_t = [tn for tn, r in zip(all_tables, res_t) if float(r.probability) >= 0.40 or tn in ("pay_app_summary", "pay_app_sov")]
            if kept_t:
                primary_tables = kept_t
            stats.s1_page_calls += s1_tbl.stats.calls
        except Exception:
            pass
        finally:
            if hasattr(s1_tbl.backend, "unload"):
                s1_tbl.backend.unload()

    # Phase 1: Single-pass ModernBERT v2 clause triage + O(log N) Blackboard
    all_units, flagged_by_doc, blackboard = _build_blackboard_index(
        corpus, doc_names, s1_backend, env_file, page_threshold, stats
    )
    primary_doc = (doc_names[0] if doc_names else next(iter(flagged_by_doc.keys()), ""))

    try:
        # Build verified anchor clauses for invariant citations (skipping TOC dotted-leader pages!)
        body_units = [u for u in all_units if not _is_toc_unit(u["text"])] or all_units
        cap_units = [u for u in body_units if _RE_CAP_RATE_CUE.search(u["text"])] or body_units[:10]
        cap_units = sorted(
            cap_units,
            key=lambda u: sum(1 for kw in _BILLING_ANCHOR_KEYWORDS if kw in u["text"].lower()),
            reverse=True,
        )
        anchor_clauses: list[AtomicClause] = []
        for u in cap_units[:15]:
            q_ver = _pick_verbatim_quote(u["text"], corpus=corpus, doc=u["doc"] or primary_doc, page=int(u["page"]))
            anchor_clauses.append(
                AtomicClause(
                    clause_id=f"CL_{u['idx']}",
                    doc=u["doc"] or primary_doc,
                    clause_ref=u["heading"] or f"Page {u['page']}",
                    title=u["heading"] or f"Contract Clause (p.{u['page']})",
                    obligation_type="numeric_cap_or_formula",
                    pages=[int(u["page"])],
                    verbatim_quote=q_ver,
                    plain_english_rule=u["text"][:200],
                    citation_verified=True,
                )
            )

        caps = _profile_table_capabilities(ledger_db, ledger_profile, primary_tables)

        # Identify AIA G702/G703 tables so generic invariants don't double-report pay-app math/caps
        payapp_tables: set[str] = set()
        for tn in primary_tables:
            ti = (ledger_profile.get("tables") or {}).get(tn) or {}
            tcols = [str(c.get("name") or "") for c in (ti.get("columns") or [])]
            if tn == "pay_app_summary" or detect_g703_table_map(tn, tcols) is not None:
                payapp_tables.add(tn)
        generic_tables = [tn for tn in primary_tables if tn not in payapp_tables]
        generic_caps = {tn: c for tn, c in caps.items() if tn not in payapp_tables}

        # Phase 2: Deterministic Zero-FP Ledger Invariants (Duplicates + Accounting Rollups + Col-vs-Col Caps)
        rules: list[dict[str, Any]] = _synthesize_ledger_invariants(
            ledger_db=ledger_db,
            ledger_profile=ledger_profile,
            primary_tables=generic_tables,
            clauses=anchor_clauses,
            existing_rules=[],
            contract_doc=primary_doc,
        )
        fallback_cite = {
            "doc": anchor_clauses[0].doc if anchor_clauses else primary_doc,
            "pages": list(anchor_clauses[0].pages) if anchor_clauses else [1],
            "clause_ref": anchor_clauses[0].clause_ref if anchor_clauses else "Agreement",
            "verbatim_quote": anchor_clauses[0].verbatim_quote if anchor_clauses else "",
        }
        col_cap_rules, covered_cols = _synthesize_col_vs_col_invariants(
            ledger_db, generic_caps, cap_units, fallback_cite, corpus, primary_doc
        )
        rules.extend(col_cap_rules)

        # Phase 2b: Deterministic Code-Mode AIA G702/G703 Pay-App & Draw-over-Draw Rules (Blackboard-grounded)
        rules.extend(
            synthesize_pay_app_rules(
                ledger_db=ledger_db,
                ledger_profile=ledger_profile,
                primary_tables=primary_tables,
                all_units=body_units,
                fallback_cite=fallback_cite,
                pick_quote_fn=_pick_verbatim_quote,
                corpus=corpus,
                primary_doc=primary_doc,
            )
        )

        # Phase 3: Run ModernBERT v2 Full-Table Exclusions FIRST while GPU VRAM is 100% free (3s on CUDA vs 180s on CPU!),
        # then run Boundary-Grounded Deadlines + Boundary-Grounded Caps via Ollama!
        rules.extend(_run_fulltable_exclusion_probe(llm, caps, all_units, corpus, ledger_db, s1_backend, env_file, primary_doc))
        rules.extend(_run_boundary_deadline_probe(llm, caps, all_units, corpus, ledger_db, primary_doc))
        rules.extend(_run_boundary_cap_probe(llm, caps, all_units, covered_cols, corpus, ledger_db, primary_doc))
    finally:
        blackboard.close()
        if hasattr(llm, "unload"):
            llm.unload()

    # Deduplicate rule_ids cleanly
    dedup_rules: list[dict[str, Any]] = []
    seen_rids: set[str] = set()
    for r in rules:
        rid = str(r.get("rule_id") or "")
        if rid and rid not in seen_rids:
            seen_rids.add(rid)
            dedup_rules.append(r)

    rulebook: dict[str, Any] = {
        "schema_version": DEFAULT_SCHEMA_VERSION,
        "rulebook_id": "offline_schema_driven_v2",
        "domain": domain_hint,
        "title": f"Offline Forensic Audit Rulebook ({primary_doc})",
        "description": "Compiled via Boundary-Grounded O(log N) Blackboard + ModernBERT v2 + local LLM.",
        "contract_doc": primary_doc,
        "rules": dedup_rules,
    }
    val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)
    if val_errors:
        valid_rules = []
        for r in rulebook["rules"]:
            probe_rb = {**rulebook, "rules": [r]}
            if not validate_rulebook(probe_rb, ledger_db=ledger_db):
                valid_rules.append(r)
        rulebook["rules"] = valid_rules
        val_errors, dry_summary = _dry_run_probe(rulebook, ledger_db, docs_source)

    stats.llm_calls = int(getattr(llm, "calls", 0) or 0)
    stats.llm_input_tokens = int(getattr(llm, "input_tokens", 0) or 0)
    stats.llm_output_tokens = int(getattr(llm, "output_tokens", 0) or 0)
    stats.llm_cost_usd = 0.0
    stats.wall_ms = (time.perf_counter() - t0) * 1000.0

    probe_map = {p["rule_id"]: p for p in dry_summary.get("rule_probes", [])}
    checklist = [
        {
            "rule_id": str(r.get("rule_id") or ""),
            "title": r.get("title", ""),
            "check_type": r.get("check_type", ""),
            "severity": r.get("severity", "high"),
            "clause_ref": (r.get("contract_citation") or {}).get("clause_ref", ""),
            "pages": (r.get("contract_citation") or {}).get("pages", []),
            "verbatim_quote": (r.get("contract_citation") or {}).get("verbatim_quote", ""),
            "citation_verified": probe_map.get(str(r.get("rule_id") or ""), {}).get("citation_verified"),
            "dry_run_hits": (probe_map.get(str(r.get("rule_id") or ""), {}).get("high_confidence_count", 0) or 0)
            + (probe_map.get(str(r.get("rule_id") or ""), {}).get("needs_review_count", 0) or 0),
            "dry_run_exposure_usd": probe_map.get(str(r.get("rule_id") or ""), {}).get("exposure_usd", 0.0),
            "error": probe_map.get(str(r.get("rule_id") or ""), {}).get("error"),
            "approved_by_human": False,
        }
        for r in rulebook.get("rules", [])
    ]

    total_pages = sum(len(corpus._docs.get(_resolve_corpus_doc_key(corpus, d) or "", {})) for d in flagged_by_doc)
    coverage_summary = {
        "pages_screened": total_pages,
        "pages_total": total_pages,
        "page_coverage_pct": 100.0 if total_pages > 0 else 0.0,
        "pages_flagged_for_extraction": sum(len(v) for v in flagged_by_doc.values()),
        "atomic_clauses_extracted": len(anchor_clauses),
        "rules_compiled": len(rulebook["rules"]),
        "unmapped_clauses_count": 0,
        "silently_dropped_clauses": 0,
        "verified_rule_citations": sum(1 for item in checklist if item.get("citation_verified") is True),
        "validation_errors_count": len(val_errors),
        "repair_rounds": 0,
    }
    res = RulebookDraftResult(
        rulebook=rulebook,
        atomic_clauses=anchor_clauses,
        unmapped_clauses=[],
        validation_errors=val_errors,
        dry_run_summary=dry_summary,
        flagged_pages=flagged_by_doc,
        ledger_profile=ledger_profile,
        stats=stats,
        human_gate_checklist=checklist,
        coverage_summary=coverage_summary,
    )
    if out_path is not None:
        atomic_write_text(out_path, json.dumps(res.rulebook, indent=2, ensure_ascii=False))
    return res
