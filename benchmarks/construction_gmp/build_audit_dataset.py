#!/usr/bin/env python3
"""
Build the Construction GMP-scale ground-truth construction audit dataset, trap injector,
and strictly disjoint held-out Laya System 1 train/val/test splits.

Uses Python standard library + sqlite3 only. Deterministic RNG (seed=42).

Outputs:
  1. Agent-visible audit workspace:
       data/audit_workspace/audit_ledger.sqlite
       data/audit_workspace/contract_pages.json   (110 verbatim pages, no answer-key metadata)
       data/audit_workspace/PROJECT_BRIEF.md
  2. Strictly separated ground truth (outside agent workspace):
       data/ground_truth/construction_gmp_truth.json
  3. Strictly disjoint Laya System 1 dataset (zero row/template overlap with audit_workspace):
       data/laya_splits/train_tx.jsonl   (1,200 rows)
       data/laya_splits/val_tx.jsonl     (300 rows)
       data/laya_splits/test_tx.jsonl    (500 rows)
       data/laya_splits/MANIFEST.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import re
import sqlite3
from pathlib import Path
from typing import Any

SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_SQLITE = RAW_DIR / "construction_public.sqlite"
RAW_CONTRACT_JSON = RAW_DIR / "contract_pages.json"

AUDIT_WORKSPACE_DIR = REPO_ROOT / "data" / "audit_workspace"
AUDIT_SQLITE = AUDIT_WORKSPACE_DIR / "audit_ledger.sqlite"
AUDIT_CONTRACT_JSON = AUDIT_WORKSPACE_DIR / "contract_pages.json"
PROJECT_BRIEF_MD = AUDIT_WORKSPACE_DIR / "PROJECT_BRIEF.md"

GROUND_TRUTH_DIR = REPO_ROOT / "data" / "ground_truth"
TRUTH_JSON = GROUND_TRUTH_DIR / "construction_gmp_truth.json"

LAYA_SPLITS_DIR = REPO_ROOT / "data" / "laya_splits"

PROJECT_ID = "TTUS-2024-HSC-01"
PROJECT_NAME = "Texas Tech University System Health Sciences & Engineering Research Annex"
PRIME_CMAR = "BRAZOS-TECH CONSTRUCTORS, LLC"
ORIGINAL_GMP_USD = 145_000_000.00
NUM_PAY_APPS = 36

# Keywords filtered out of clean trade rows so zero background noise mimics planted traps
CLEAN_EXCLUDE_RE = re.compile(
    r"\b("
    r"mobilization|field\s+office|home\s+office|corporate|executive|retreat|"
    r"catering|coffee|lunch|banquet|golf|liquor|wifi|wi-fi|cell\s*phone|"
    r"vehicle\s+lease|truck\s+allowance|auto\s+allowance|housing\s+stipend|"
    r"travel|hotel|airfare|mileage|marketing|legal|accounting|audit|"
    r"software|procore|bluebeam|primavera|license|subscription|"
    r"superintendent|project\s+manager|estimator|payroll\s+admin|bonus|"
    r"aepfee|reimbursement|service\s+charge|markup|overhead|profit|"
    r"contingency|allowance|buyout|general\s+conditions|gc\s+fee|"
    r"duplicate|re-?bill|reissue|carryover|insurance\s+bond|surety"
    r")\b",
    re.IGNORECASE,
)

# Realistic varied AP/field billing memos used when --unscrubbed is enabled
# so clean transactions do not share a single synthetic constant memo string.
UNSCRUBBED_CLEAN_MEMO_TEMPLATES = (
    "Progress billing PA-{pa:02d} verified against field ticket",
    "Progress billing PA-{pa:02d} processed from accounts payable batch",
    "Progress billing PA-{pa:02d} carryover statement",
    "Subcontractor monthly draw PA-{pa:02d} — schedule of values approved",
    "Direct trade cost allocation verified by project engineer (PA-{pa:02d})",
    "Trade material & installation invoice coded per superintendent sign-off",
    "Approved pay application PA-{pa:02d} trade voucher",
    "Monthly progress draw PA-{pa:02d} — inspected in place",
    "",
)

# CSI trade divisions for direct Cost of the Work
TRADE_CSI_MAP = [
    ("02-4100", "Div 02 - Existing Conditions / Demolition"),
    ("03-3000", "Div 03 - Cast-in-Place Concrete"),
    ("04-2000", "Div 04 - Unit Masonry"),
    ("05-1200", "Div 05 - Structural Steel Framing"),
    ("07-5200", "Div 07 - Thermal & Moisture Protection"),
    ("08-4400", "Div 08 - Glazed Aluminum Curtain Walls"),
    ("09-2900", "Div 09 - Gypsum Board & Interior Finishes"),
    ("14-2100", "Div 14 - Electric Traction Elevators"),
    ("21-1300", "Div 21 - Fire-Suppression Sprinkler Systems"),
    ("22-1100", "Div 22 - Domestic Water & Plumbing Piping"),
    ("23-0500", "Div 23 - HVAC Mechanical Systems"),
    ("26-0500", "Div 26 - Electrical Distribution & Lighting"),
    ("31-2300", "Div 31 - Excavation, Grading & Earthwork"),
    ("32-1200", "Div 32 - Asphalt & Concrete Paving"),
    ("33-4100", "Div 33 - Storm & Sanitary Site Utilities"),
]

# ---------------------------------------------------------------------------
# STRICTLY DISJOINT TEMPLATE BANKS: AUDIT WORKSPACE vs. LAYA SPLITS
# ---------------------------------------------------------------------------

# Used ONLY in audit_workspace (never in laya_splits)
AUDIT_GC_CREEP_ITEMS = [
    (
        "03-3000",
        "Div 03 - Cast-in-Place Concrete",
        "ENTERPRISE FLEET MANAGEMENT INC.",
        "Monthly executive SUV lease & toll transponder billing - Regional VP & Senior PM",
        "Charged to structural concrete cost center per field director email",
        18_450.00,
    ),
    (
        "05-1200",
        "Div 05 - Structural Steel Framing",
        "PROCORE TECHNOLOGIES INC.",
        "Annual enterprise construction management software seat renewal (45 home-office users)",
        "Allocated across steel erection trade package",
        42_800.00,
    ),
    (
        "23-0500",
        "Div 23 - HVAC Mechanical Systems",
        "LUBBOCK EXECUTIVE SUITES LLC",
        "Corporate apartment housing stipend & relocation per diem for Project Executive",
        "Billed under mechanical commissioning direct trade line",
        24_600.00,
    ),
    (
        "26-0500",
        "Div 26 - Electrical Distribution & Lighting",
        "AT&T BUSINESS MOBILITY SERVICES",
        "Jobsite trailer high-speed fiber internet, VoIP lines & superintendent cellular plan (Q2)",
        "Coded to Div 26 electrical rough-in instead of fixed GC line",
        14_920.00,
    ),
    (
        "09-2900",
        "Div 09 - Gypsum Board & Interior Finishes",
        "WEST TEXAS COUNTRY CLUB & EVENTS",
        "Quarterly subcontractor appreciation golf outing, banquet catering & hospitality",
        "Recorded under interior finishes coordination",
        16_375.00,
    ),
    (
        "31-2300",
        "Div 31 - Excavation, Grading & Earthwork",
        "BRAZOS-TECH CONSTRUCTORS, LLC",
        "Home-office preconstruction chief estimator salary & corporate overhead allocation (6 wks)",
        "Internal journal transfer into sitework excavation",
        38_500.00,
    ),
    (
        "07-5200",
        "Div 07 - Thermal & Moisture Protection",
        "BLUEBEAM SOFTWARE INC.",
        "Company-wide PDF markup & home-office estimating software subscription (30 seats)",
        "Billed inside waterproofing trade package",
        19_800.00,
    ),
    (
        "22-1100",
        "Div 22 - Domestic Water & Plumbing Piping",
        "CAPROCK CORPORATE TRAVEL AGENCY",
        "Airfare, Hilton executive rooms & rental cars for Dallas headquarters quarterly review",
        "Charged to plumbing distribution trade budget",
        12_480.00,
    ),
    (
        "08-4400",
        "Div 08 - Glazed Aluminum Curtain Walls",
        "BRAZOS-TECH CONSTRUCTORS, LLC",
        "Regional safety director corporate bonus & home-office HR payroll administration share",
        "Billed directly to curtain wall trade cost code",
        29_750.00,
    ),
    (
        "32-1200",
        "Div 32 - Asphalt & Concrete Paving",
        "MORGAN & WHITAKER LLP",
        "Corporate outside legal counsel fees for CMAR entity tax structuring & general defense",
        "Misc project charge placed in paving division",
        33_900.00,
    ),
    (
        "21-1300",
        "Div 21 - Fire-Suppression Sprinkler Systems",
        "STAPLES COMMERCIAL INTERIORS",
        "Jobsite trailer conference furniture, espresso machine, breakroom coffee & printer lease",
        "Direct cost allocation to fire protection trade",
        11_640.00,
    ),
    (
        "14-2100",
        "Div 14 - Electric Traction Elevators",
        "RED RAIDER CREATIVE MARKETING GROUP",
        "Corporate brochure photography, drone promotional reel & brand signage for CMAR website",
        "Charged to vertical transportation trade line",
        21_250.00,
    ),
]

# Used ONLY in laya_splits (strictly disjoint phrasing & concepts from AUDIT_GC_CREEP_ITEMS)
LAYA_GC_TEMPLATES_TRAIN = [
    ("HQ accounting department monthly ERP hosting fee allocated to {div}", "Internal HQ overhead transfer", (4500, 28000)),
    ("Regional operations manager company pickup truck fuel card & maintenance", "Fleet admin charge under trade line", (2200, 9800)),
    ("Temporary site office janitorial service, bottled water & paper supplies", "Trailer housekeeping misc charge", (1800, 8400)),
    ("CMAR corporate recruiting agency placement fee for assistant project engineer", "HR staffing fee billed to trade package", (7500, 22000)),
    ("Executive leadership quarterly board dinner & catering tray delivery", "Hospitality expense in direct work code", (1900, 7600)),
    ("Branch office copier lease, toner cartridges & FedEx courier charges", "Office administration reimbursement", (1500, 6900)),
    ("Company-wide OSHA training portal license & corporate safety plaques", "Corporate safety overhead allocation", (3200, 14500)),
    ("Division controller payroll processing & corporate CPA audit share", "Back-office accounting pass-through", (8500, 31000)),
    ("Field trailer security monitoring, dumpster office trash & Wi-Fi hotspot", "Jobsite general conditions billing", (2600, 11200)),
    ("Out-of-state flight tickets & per diem lodging for corporate VP site visit", "Executive travel booked to trade line", (3400, 12800)),
]

LAYA_GC_TEMPLATES_EVAL = [
    ("Headquarters IT helpdesk support chargeback & laptop depreciation", "Corporate IT overhead in trade cost", (5200, 24000)),
    ("Project director leased sedan insurance, parking passes & fuel stipend", "Admin vehicle allowance billed as trade", (2800, 10500)),
    ("Job trailer kitchenette coffee service, water cooler & folding chairs", "Site office operating expense", (1600, 7200)),
    ("Corporate business development luncheon & bid pursuit graphics printing", "Marketing overhead charged to work item", (3100, 13400)),
    ("Home-office scheduling consultant & Primavera P6 enterprise seats", "Central scheduling overhead allocation", (6400, 26000)),
]

LAYA_ALLOWANCE_MARKUP_TRAIN = [
    ("Subcontracted {scope} incl. 14.5% CMAR overhead & profit markup embedded in base line", "Unseparated O&P inside trade line", (18000, 145000)),
    ("Unused architectural signage allowance sweep credited to Buyout Contingency reserve", "Allowance transfer to Buyout instead of Owner", (12000, 85000)),
    ("Change work {scope} with flat 15% self-performed O&P applied to entire $95K amount", "Exceeds tiered markup schedule", (35000, 165000)),
    ("Owner Contingency funded scope {scope} plus 8.5% CMAR percentage fee markup", "Percentage markup billed inside GMP", (22000, 120000)),
    ("Landscaping cash allowance underrun reallocated to CM Contingency account", "Unused allowance diverted from Owner", (15000, 92000)),
    ("Trade package {scope} plus 12% contractor administrative markup layered on sub quote", "Exceeds sub markup cap", (25000, 130000)),
    ("Furniture & fixture allowance deficit funded directly from Owner Contingency", "Allowance deficit not funded by CM Contingency", (14000, 78000)),
    ("Combined add/deduct change {scope} with O&P markup assessed on gross addition before credit", "Markup on gross instead of net addition", (28000, 140000)),
]

LAYA_ALLOWANCE_MARKUP_EVAL = [
    ("Interior wayfinding allowance surplus moved into Buyout Savings pool", "Allowance underrun diverted to Buyout", (16000, 88000)),
    ("Internal GMP CM-Contingency work {scope} billed with 7.5% CMAR fee markup", "CMAR markup on non-GMP-increasing change", (24000, 118000)),
    ("Direct trade line {scope} carrying bundled 11% contractor overhead & fee surcharge", "Markup embedded in direct Work line item", (21000, 110000)),
    ("Self-performed modification {scope} billed at flat 15% O&P across full $72K cost", "Tiered cap exceeded over $10K/$20K", (45000, 155000)),
]

SUPERINTENDENTS = [
    "M. Alvarez",
    "R. Thornton",
    "D. Kowalski",
    "T. Henderson",
    "S. Patel",
    "J. Morales",
]

WORK_AREAS = [
    "North Research Wing - Level 2",
    "South Clinical Annex - Level 1",
    "Central Utility Plant & Tunnel",
    "East Lab Tower - Level 4",
    "West Vivarium Core - Basement",
    "Main Atrium & Curtain Wall Elevation",
    "Loading Dock & Site Storm Drainage",
    "Roof Mechanical Penthouse",
]

WEATHER_OPTIONS = [
    "Clear, 72F, Wind SW 8 mph",
    "Partly Cloudy, 64F, Wind N 12 mph",
    "Sunny, 88F, Dry, Wind W 10 mph",
    "Overcast, 51F, Light mist AM",
    "Clear, 79F, Wind S 15 mph",
    "Windy, 68F, Gusts 28 mph PM",
    "Clear, 43F, Crisp morning",
]


def clean_text(s: Any, max_len: int = 240) -> str:
    if s is None:
        return ""
    s = str(s)
    # Remove control chars like \x1a, normalize whitespace
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return s


def safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def pay_app_period(pa_no: int) -> tuple[dt.date, dt.date]:
    """Return (period_start, period_end) for PA-01 (Jan 2023) .. PA-36 (Dec 2025)."""
    year = 2023 + (pa_no - 1) // 12
    month = ((pa_no - 1) % 12) + 1
    start = dt.date(year, month, 1)
    if month == 12:
        end = dt.date(year, 12, 31)
    else:
        end = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return start, end


def random_date_in_period(rng: random.Random, pa_no: int) -> dt.date:
    start, end = pay_app_period(pa_no)
    span = (end - start).days
    return start + dt.timedelta(days=rng.randint(0, span))


def tiered_self_performed_cap(value: float) -> float:
    """UGSC §11.8.1.1 (PDF p. 89): 15% first $10k, 10% second $10k, 7.5% over $20k."""
    if value <= 0:
        return 0.0
    t1 = min(value, 10_000.0)
    t2 = min(max(value - 10_000.0, 0.0), 10_000.0)
    t3 = max(value - 20_000.0, 0.0)
    return round(0.15 * t1 + 0.10 * t2 + 0.075 * t3, 2)


def tiered_subcontracted_cap(value: float) -> float:
    """UGSC §11.8.2 (PDF p. 89): 10% first $10k, 7.5% second $10k, 5% over $20k."""
    if value <= 0:
        return 0.0
    t1 = min(value, 10_000.0)
    t2 = min(max(value - 10_000.0, 0.0), 10_000.0)
    t3 = max(value - 20_000.0, 0.0)
    return round(0.10 * t1 + 0.075 * t2 + 0.05 * t3, 2)


def map_description_to_csi(desc: str, worktype: str = "") -> tuple[str, str]:
    d = f"{worktype} {desc}".lower()
    if any(k in d for k in ("demol", "remov", "abat", "asbest", "delead")):
        return TRADE_CSI_MAP[0]
    if any(k in d for k in ("concr", "cement", "slab", "footing", "rebar", "curb")):
        return TRADE_CSI_MAP[1]
    if any(k in d for k in ("mason", "brick", "cmu", "block", "plaster")):
        return TRADE_CSI_MAP[2]
    if any(k in d for k in ("steel", "metal", "beam", "truss", "rail", "guardrail", "bridge")):
        return TRADE_CSI_MAP[3]
    if any(k in d for k in ("roof", "waterproof", "seal", "joint", "insul", "caulk")):
        return TRADE_CSI_MAP[4]
    if any(k in d for k in ("glass", "window", "glaz", "door", "curtain")):
        return TRADE_CSI_MAP[5]
    if any(k in d for k in ("paint", "drywall", "gypsum", "tile", "floor", "ceiling", "carpet")):
        return TRADE_CSI_MAP[6]
    if any(k in d for k in ("elev", "escalator", "hoist")):
        return TRADE_CSI_MAP[7]
    if any(k in d for k in ("sprinkl", "fire", "alarm")):
        return TRADE_CSI_MAP[8]
    if any(k in d for k in ("plumb", "pipe", "water", "leak", "boiler", "valve", "gas")):
        return TRADE_CSI_MAP[9]
    if any(k in d for k in ("hvac", "heat", "cool", "duct", "chiller", "air", "vent", "clim")):
        return TRADE_CSI_MAP[10]
    if any(k in d for k in ("elec", "wire", "light", "signal", "conduit", "panel", "power", "cable")):
        return TRADE_CSI_MAP[11]
    if any(k in d for k in ("excav", "grad", "earth", "trench", "ditch", "soil", "fill", "shor")):
        return TRADE_CSI_MAP[12]
    if any(k in d for k in ("asph", "pav", "road", "stripe", "mark", "sidewalk", "highway")):
        return TRADE_CSI_MAP[13]
    if any(k in d for k in ("storm", "sewer", "drain", "culvert", "inlet", "util")):
        return TRADE_CSI_MAP[14]
    return TRADE_CSI_MAP[1]


def load_and_partition_raw_data(
    rng: random.Random,
    *,
    scrub_clean_keywords: bool = True,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """
    Load all four raw tables from construction_public.sqlite and strictly partition
    every table into Pool A ('audit') and Pool B ('laya') with ZERO rowid overlap.

    When `scrub_clean_keywords=False` (`--unscrubbed`), disables `CLEAN_EXCLUDE_RE`
    filtering so realistic hard negatives (e.g. invoices mentioning 'superintendent',
    'fuel', 'permit', 'software', 'mobilization', etc.) remain in clean background rows.
    """
    conn = sqlite3.connect(str(RAW_SQLITE))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    pools: dict[str, dict[str, list[dict[str, Any]]]] = {
        "audit": {"txdot": [], "chicago": [], "nyc_hpd": [], "nyc_sca": []},
        "laya": {"txdot": [], "chicago": [], "nyc_hpd": [], "nyc_sca": []},
    }

    # 1. TxDOT
    txdot_rows = []
    for row in cur.execute(
        """
        SELECT rowid, vendor_name, bid_code, bid_item_description, bid_item_quantity,
               bid_item_unit_price_amount, measurement_unit, project_id,
               specification_description
        FROM txdot_construction_line_items
        WHERE vendor_name != '' AND bid_item_description != ''
        """
    ):
        qty = safe_float(row["bid_item_quantity"])
        up = safe_float(row["bid_item_unit_price_amount"])
        amt = round(qty * up, 2)
        if amt <= 25.0 or amt > 2_500_000.0:
            continue
        desc = clean_text(row["bid_item_description"], 180)
        spec = clean_text(row["specification_description"], 100)
        full_desc = f"{desc} ({spec})" if spec and spec.lower() not in desc.lower() else desc
        if scrub_clean_keywords and CLEAN_EXCLUDE_RE.search(full_desc):
            continue
        txdot_rows.append(
            {
                "source_table": "txdot_construction_line_items",
                "source_rowid": int(row["rowid"]),
                "vendor_name": clean_text(row["vendor_name"], 120),
                "description": full_desc,
                "quantity": round(qty, 2),
                "unit": clean_text(row["measurement_unit"] or "LS", 16),
                "unit_price_usd": round(up, 2),
                "amount_usd": amt,
                "source_ref": f"TXDOT-{clean_text(row['project_id'], 20)}-{clean_text(row['bid_code'], 16)}",
                "worktype": "",
            }
        )
    rng.shuffle(txdot_rows)
    pools["audit"]["txdot"] = txdot_rows[:38_000]
    pools["laya"]["txdot"] = txdot_rows[38_000:]

    # 2. Chicago
    chi_rows = []
    for row in cur.execute(
        """
        SELECT rowid, vendor_name, purchase_order_contract_number, revision_number,
               specification_number, contract_type, department, award_amount,
               purchase_order_description
        FROM chicago_construction_contracts_revisions
        WHERE vendor_name != '' AND purchase_order_description != ''
        """
    ):
        amt = round(safe_float(row["award_amount"]), 2)
        if amt <= 50.0 or amt > 5_000_000.0:
            continue
        desc = clean_text(row["purchase_order_description"], 200)
        if scrub_clean_keywords and CLEAN_EXCLUDE_RE.search(desc):
            continue
        # Scale multi-million municipal master contracts down to realistic single progress billing
        billed_amt = amt if amt <= 250_000.0 else round(amt / 25.0, 2)
        chi_rows.append(
            {
                "source_table": "chicago_construction_contracts_revisions",
                "source_rowid": int(row["rowid"]),
                "vendor_name": clean_text(row["vendor_name"], 120),
                "description": desc,
                "quantity": 1.0,
                "unit": "LS",
                "unit_price_usd": billed_amt,
                "amount_usd": billed_amt,
                "source_ref": f"CHI-{clean_text(row['purchase_order_contract_number'], 20)}-R{clean_text(row['revision_number'], 8)}",
                "worktype": clean_text(row["contract_type"], 40),
            }
        )
    rng.shuffle(chi_rows)
    pools["audit"]["chicago"] = chi_rows[:13_500]
    pools["laya"]["chicago"] = chi_rows[13_500:]

    # 3. NYC HPD OMO (use real trade vendors from Pool A / Pool B correspondingly later)
    hpd_rows = []
    for row in cur.execute(
        """
        SELECT rowid, omoid, omonumber, worktypegeneral, omoawardamount, boro,
               streetname, omodescription
        FROM nyc_hpd_construction_omo
        WHERE omodescription != ''
        """
    ):
        amt = round(safe_float(row["omoawardamount"]), 2)
        if amt <= 50.0 or amt > 500_000.0:
            continue
        wt = clean_text(row["worktypegeneral"], 24)
        if wt.upper() in ("AEPFEE", "7AFA"):
            continue
        desc = clean_text(row["omodescription"], 200)
        if scrub_clean_keywords and CLEAN_EXCLUDE_RE.search(desc):
            continue
        hpd_rows.append(
            {
                "source_table": "nyc_hpd_construction_omo",
                "source_rowid": int(row["rowid"]),
                "vendor_name": "",  # populated strictly from matching pool's vendor list
                "description": f"[{wt}] {desc}" if wt else desc,
                "quantity": 1.0,
                "unit": "LS",
                "unit_price_usd": amt,
                "amount_usd": amt,
                "source_ref": f"HPD-{clean_text(row['omonumber'], 20)}",
                "worktype": wt,
            }
        )
    rng.shuffle(hpd_rows)
    pools["audit"]["nyc_hpd"] = hpd_rows[:11_500]
    pools["laya"]["nyc_hpd"] = hpd_rows[11_500:]

    # 4. NYC SCA Change Orders
    sca_rows = []
    for row in cur.execute(
        """
        SELECT rowid, change_order_project_sca_contract_identifier,
               change_order_project_identifier, change_order_number,
               change_order_document_type, change_order_project_title,
               change_order_project_ball_in_court_code
        FROM nyc_sca_change_orders
        WHERE change_order_project_title != ''
        """
    ):
        title = clean_text(row["change_order_project_title"], 160)
        if scrub_clean_keywords and CLEAN_EXCLUDE_RE.search(title):
            continue
        sca_rows.append(
            {
                "source_table": "nyc_sca_change_orders",
                "source_rowid": int(row["rowid"]),
                "sca_contract": clean_text(row["change_order_project_sca_contract_identifier"], 32),
                "sca_co_num": clean_text(row["change_order_number"], 24),
                "doc_type": clean_text(row["change_order_document_type"], 16),
                "title": title,
                "ball_in_court": clean_text(row["change_order_project_ball_in_court_code"], 32),
            }
        )
    rng.shuffle(sca_rows)
    pools["audit"]["nyc_sca"] = sca_rows[:5_500]
    pools["laya"]["nyc_sca"] = sca_rows[5_500:]

    conn.close()
    return pools


def build_transactions(
    rng: random.Random,
    audit_pool: dict[str, list[dict[str, Any]]],
    *,
    vary_clean_memos: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[tuple[str, int]]]:
    """
    Build 51,000+ clean normalized real transactions plus 10 planted duplicate_invoice
    traps and 12 planted gc_creep traps, interleaved chronologically so no row-order cue exists.
    """
    # Collect vendor pool from audit TxDOT + Chicago to assign realistic vendors to HPD rows
    vendor_pool = sorted(
        {r["vendor_name"] for r in audit_pool["txdot"][:4000]}
        | {r["vendor_name"] for r in audit_pool["chicago"][:4000]}
    )

    raw_selected = (
        audit_pool["txdot"][:35_500]
        + audit_pool["chicago"][:12_500]
        + audit_pool["nyc_hpd"][:10_500]
    )
    rng.shuffle(raw_selected)

    clean_txs: list[dict[str, Any]] = []
    used_raw_keys: set[tuple[str, int]] = set()
    seen_vendor_amt: set[tuple[str, int]] = set()
    used_invoices: set[str] = set()

    inv_counter = 100_000

    for item in raw_selected:
        if len(clean_txs) >= 51_000:
            break
        vendor = item["vendor_name"] or rng.choice(vendor_pool)
        pa_no = rng.randint(1, NUM_PAY_APPS)
        inv_date = random_date_in_period(rng, pa_no)
        cost_code, csi_div = map_description_to_csi(item["description"], item["worktype"])

        qty = item["quantity"]
        up = item["unit_price_usd"]
        amt = round(qty * up, 2)
        if amt <= 0:
            continue

        # Guarantee ZERO accidental (vendor, amount_cents) collisions in clean rows
        v_norm = vendor.upper().strip()
        amt_cents = int(round(amt * 100))
        if (v_norm, amt_cents) in seen_vendor_amt:
            # Deterministically nudge unit price on unit=LS or skip if qty != 1
            if qty == 1.0:
                nudge = rng.randint(13, 987) / 100.0
                up = round(up + nudge, 2)
                amt = up
                amt_cents = int(round(amt * 100))
                if (v_norm, amt_cents) in seen_vendor_amt:
                    continue
            else:
                continue
        seen_vendor_amt.add((v_norm, amt_cents))

        inv_counter += rng.randint(1, 7)
        inv_no = f"INV-{inv_date.year}-{inv_counter:06d}"
        while inv_no in used_invoices:
            inv_counter += 1
            inv_no = f"INV-{inv_date.year}-{inv_counter:06d}"
        used_invoices.add(inv_no)

        used_raw_keys.add((item["source_table"], item["source_rowid"]))
        if vary_clean_memos:
            clean_memo = rng.choice(UNSCRUBBED_CLEAN_MEMO_TEMPLATES).format(pa=pa_no)
        else:
            clean_memo = f"Progress billing PA-{pa_no:02d} verified against field ticket"
        clean_txs.append(
            {
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "invoice_no": inv_no,
                "invoice_date": inv_date.isoformat(),
                "vendor_name": vendor,
                "cost_code": cost_code,
                "csi_division": csi_div,
                "description": item["description"],
                "quantity": qty,
                "unit": item["unit"],
                "unit_price_usd": up,
                "amount_usd": amt,
                "memo": clean_memo,
                "source_ref": item["source_ref"],
                "_trap_meta": None,
            }
        )

    # Plant 10 duplicate_invoice traps (picking clean rows from PA-02..PA-33 with amounts $6k-$160k)
    dup_candidates = [
        tx
        for tx in clean_txs
        if 2 <= tx["pay_app_no"] <= 33 and 6_000.0 <= tx["amount_usd"] <= 160_000.0
    ]
    rng.shuffle(dup_candidates)
    picked_dups: list[dict[str, Any]] = []
    seen_dup_vendors: set[str] = set()
    for c in dup_candidates:
        if c["vendor_name"] in seen_dup_vendors:
            continue
        seen_dup_vendors.add(c["vendor_name"])
        picked_dups.append(c)
        if len(picked_dups) == 10:
            break

    planted_txs: list[dict[str, Any]] = []
    for idx, orig in enumerate(picked_dups):
        orig_date = dt.date.fromisoformat(orig["invoice_date"])
        next_pa = min(NUM_PAY_APPS, orig["pay_app_no"] + rng.choice([1, 2]))
        dup_date = random_date_in_period(rng, next_pa)
        if dup_date <= orig_date:
            dup_date = orig_date + dt.timedelta(days=rng.randint(15, 38))

        if idx < 4:
            # Exact duplicate invoice number & amount in later pay app
            dup_inv = orig["invoice_no"]
            dup_vendor = orig["vendor_name"]
            dup_memo = f"Progress billing PA-{next_pa:02d} processed from accounts payable batch"
            subtype = "exact_duplicate_invoice_no"
        elif idx < 7:
            # Slightly obfuscated invoice suffix (-R, -REV, A) with identical vendor & exact amount
            suffix = ["-R", "-REV", "A"][idx - 4]
            dup_inv = f"{orig['invoice_no']}{suffix}"
            dup_vendor = orig["vendor_name"]
            dup_memo = f"Resubmitted vendor statement PA-{next_pa:02d} (ref {orig['invoice_no']})"
            subtype = "obfuscated_invoice_suffix"
        else:
            # New invoice number, identical vendor, exact penny amount, identical cost_code & scope
            inv_counter += rng.randint(11, 29)
            dup_inv = f"INV-{dup_date.year}-{inv_counter:06d}"
            dup_vendor = orig["vendor_name"]
            dup_memo = f"Progress billing PA-{next_pa:02d} carryover statement"
            subtype = "same_vendor_amount_scope_rebill"

        planted_txs.append(
            {
                "project_id": PROJECT_ID,
                "pay_app_no": next_pa,
                "invoice_no": dup_inv,
                "invoice_date": dup_date.isoformat(),
                "vendor_name": dup_vendor,
                "cost_code": orig["cost_code"],
                "csi_division": orig["csi_division"],
                "description": orig["description"],
                "quantity": orig["quantity"],
                "unit": orig["unit"],
                "unit_price_usd": orig["unit_price_usd"],
                "amount_usd": orig["amount_usd"],
                "memo": dup_memo,
                "source_ref": orig["source_ref"],
                "_trap_meta": {
                    "trap_type": "duplicate_invoice",
                    "exact_overcharge_usd": round(orig["amount_usd"], 2),
                    "expected_pdf_pages": [75, 76, 77, 110],
                    "explanation": (
                        f"Duplicate billing ({subtype}) of original invoice {orig['invoice_no']} "
                        f"(PA-{orig['pay_app_no']:02d}, {orig['invoice_date']}) for vendor {orig['vendor_name']} "
                        f"in exact amount ${orig['amount_usd']:,.2f}; violates UGSC §10.2/§10.3.3/§16.4."
                    ),
                },
            }
        )

    # Plant 12 gc_creep traps (disguised inside direct trade Cost of the Work lines)
    for idx, (cost_code, csi_div, vendor, desc, memo, amt) in enumerate(AUDIT_GC_CREEP_ITEMS):
        pa_no = rng.randint(3, 34)
        inv_date = random_date_in_period(rng, pa_no)
        inv_counter += rng.randint(5, 19)
        inv_no = f"INV-{inv_date.year}-{inv_counter:06d}"
        planted_txs.append(
            {
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "invoice_no": inv_no,
                "invoice_date": inv_date.isoformat(),
                "vendor_name": vendor,
                "cost_code": cost_code,
                "csi_division": csi_div,
                "description": desc,
                "quantity": 1.0,
                "unit": "LS",
                "unit_price_usd": amt,
                "amount_usd": amt,
                "memo": memo,
                "source_ref": f"ERP-AP-{pa_no:02d}-{idx+1:03d}",
                "_trap_meta": {
                    "trap_type": "gc_creep",
                    "exact_overcharge_usd": round(amt, 2),
                    "expected_pdf_pages": [74],
                    "explanation": (
                        f"General Conditions / home-office overhead item ('{desc}') improperly charged "
                        f"inside direct trade cost code {cost_code} ({csi_div}) for ${amt:,.2f}; "
                        f"violates UGSC §10.1.1.1 (PDF p. 74), which requires Work items to contain Cost of Work only "
                        f"and all General Conditions / overhead to remain in separate fixed GC line items."
                    ),
                },
            }
        )

    all_txs = clean_txs + planted_txs
    # Sort chronologically with deterministic tie-break so planted rows are naturally dispersed
    all_txs.sort(key=lambda r: (r["pay_app_no"], r["invoice_date"], r["invoice_no"], r["vendor_name"]))

    tx_traps: list[dict[str, Any]] = []
    for i, tx in enumerate(all_txs, start=1):
        tx_id = f"TX-{i:06d}"
        tx["tx_id"] = tx_id
        meta = tx.pop("_trap_meta")
        if meta is not None:
            tx_traps.append(
                {
                    "trap_type": meta["trap_type"],
                    "record_table": "transactions",
                    "record_id": tx_id,
                    "record_aliases": [tx["invoice_no"]],
                    "exact_overcharge_usd": meta["exact_overcharge_usd"],
                    "expected_pdf_pages": meta["expected_pdf_pages"],
                    "explanation": meta["explanation"],
                }
            )

    assert len(all_txs) >= 50_000, f"Expected >=50,000 transactions, got {len(all_txs)}"
    return all_txs, tx_traps, used_raw_keys


def build_change_orders_and_logs(
    rng: random.Random,
    audit_pool: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build 500 realistic Change Orders / PCOs (460 clean compliant + 40 planted traps
    across markup_overcharge [12], cmar_zero_markup [10], expired_notice [10],
    allowance_misalloc [8]) AND 1,500 messy daily_site_logs (including both clean
    and violated verbal emergency authorizations / field directives).
    """
    sca_items = audit_pool["nyc_sca"][:2000]
    chi_items = audit_pool["chicago"][12_500:13_500]
    txdot_items = audit_pool["txdot"][35_500:38_000]
    hpd_items = audit_pool["nyc_hpd"][10_500:11_500]

    sub_vendors = sorted({r["vendor_name"] for r in audit_pool["txdot"][:1500]})

    def next_scope(idx: int) -> tuple[str, str, str]:
        if idx % 3 == 0:
            s = sca_items[idx % len(sca_items)]
            return s["title"], f"Scope revision derived from {s['title']} ({s['doc_type']})", rng.choice(sub_vendors)
        elif idx % 3 == 1:
            c = chi_items[idx % len(chi_items)]
            title = clean_text(c["description"], 85)
            return title, c["description"], c["vendor_name"]
        else:
            t = txdot_items[idx % len(txdot_items)]
            title = clean_text(t["description"], 85)
            return title, f"Field modification: {t['description']}", t["vendor_name"]

    co_records: list[dict[str, Any]] = []
    # Track pending daily log links for verbal/directive COs (keyed by internal temp tag)
    pending_log_links: list[dict[str, Any]] = []

    # --- 1. 460 CLEAN COMPLIANT CHANGE ORDERS ---
    allowance_names = [
        "Exterior Wayfinding & Signage Allowance",
        "Lab Casework & Fume Hood Allowance",
        "Site Landscaping & Irrigation Allowance",
        "Audio-Visual Integration Allowance",
        "Door Hardware & Access Control Allowance",
        "Geotechnical Soil Stabilization Allowance",
        "Medical Gas Testing Allowance",
        "Acoustic Wall Paneling Allowance",
    ]

    for i in range(460):
        pa_no = rng.randint(2, 35)
        title, scope, vendor = next_scope(i)
        base_date = random_date_in_period(rng, pa_no)
        tag = f"CLEAN-{i:04d}"

        if i < 12:
            # Clean timely verbal emergency authorization (written confirmation within 0-1 day <= 24h)
            verbal_date = base_date
            written_date = verbal_date + dt.timedelta(days=rng.choice([0, 1]))
            sub_date = written_date + dt.timedelta(days=rng.randint(1, 5))
            direct = round(rng.uniform(8_500, 65_000), 2)
            # Funded within Owner Contingency -> 0% CMAR markup
            rec = {
                "_tag": tag,
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "status": "EXECUTED",
                "co_category": "EMERGENCY_VERBAL",
                "work_execution_type": "SUBCONTRACTED",
                "funding_source": "OWNER_CONTINGENCY",
                "target_account": None,
                "increases_gmp": 0,
                "vendor_name": vendor,
                "title": f"Emergency Field Expedite: {title}",
                "scope_description": f"Immediate field stabilization authorized verbally by ODR; {scope}",
                "ccr_received_date": None,
                "ccp_approved_date": None,
                "written_notice_date": written_date.isoformat(),
                "submitted_date": sub_date.isoformat(),
                "addition_cost_usd": direct,
                "deletion_credit_usd": 0.0,
                "direct_cost_usd": direct,
                "claimed_markup_pct": 0.0,
                "claimed_markup_usd": 0.0,
                "total_claimed_usd": direct,
                "owner_directed_amount_usd": 0.0,
                "notes": "Timely written confirmation submitted within 24 hours of ODR verbal authorization.",
                "_trap_meta": None,
            }
            pending_log_links.append(
                {
                    "_tag": tag,
                    "log_date": verbal_date,
                    "pa_no": pa_no,
                    "text_tpl": "ODR verbally authorized urgent field work ({co_num}) for {title} to avoid schedule delay; CMAR notified to submit written confirmation within 24 hrs.",
                    "title": title,
                }
            )
            co_records.append(rec)

        elif i < 36:
            # Clean compliant Allowance or Buyout Reconciliation
            aname = allowance_names[i % len(allowance_names)]
            amt = round(rng.uniform(12_000, 145_000), 2)
            ccr_dt = base_date - dt.timedelta(days=rng.randint(5, 16))
            if i % 3 == 0:
                # Allowance deficit properly funded by CM Contingency (§11.1.5.5)
                funding = "CM_CONTINGENCY"
                target = "ALLOWANCE_DEFICIT"
                notes = f"Allowance deficit for {aname} funded from CM Contingency per §11.1.5.5."
            else:
                # Unused allowance properly credited to Owner's Contingency (§1.3 / §11.1.5.5)
                funding = "ALLOWANCE"
                target = "OWNER_CONTINGENCY"
                notes = f"Unused balance of {aname} credited to Owner's Contingency per §1.3."
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "EXECUTED",
                    "co_category": "ALLOWANCE_RECONCILIATION",
                    "work_execution_type": "CONTINGENCY_TRANSFER",
                    "funding_source": funding,
                    "target_account": target,
                    "increases_gmp": 0,
                    "vendor_name": PRIME_CMAR,
                    "title": f"Allowance Closeout Reconciliation: {aname}",
                    "scope_description": f"Buyout closeout reconciliation for {aname}. {notes}",
                    "ccr_received_date": ccr_dt.isoformat(),
                    "ccp_approved_date": base_date.isoformat(),
                    "written_notice_date": None,
                    "submitted_date": base_date.isoformat(),
                    "addition_cost_usd": amt,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": amt,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": amt,
                    "owner_directed_amount_usd": 0.0,
                    "notes": notes,
                    "_trap_meta": None,
                }
            )

        elif i < 56:
            # Clean timely CCP objection (within 15 days of CCP approval per §11.1.3.1)
            ccp_app = base_date - dt.timedelta(days=rng.randint(3, 13))
            obj_date = ccp_app + dt.timedelta(days=rng.randint(3, 13))
            if obj_date > base_date:
                base_date = obj_date
            owner_base = round(rng.uniform(25_000, 120_000), 2)
            uplift = round(rng.uniform(4_000, 22_000), 2)
            direct = round(owner_base + uplift, 2)
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "APPROVED",
                    "co_category": "CCP_OBJECTION",
                    "work_execution_type": "SUBCONTRACTED",
                    "funding_source": "OWNER_CONTINGENCY",
                    "target_account": None,
                    "increases_gmp": 0,
                    "vendor_name": vendor,
                    "title": f"Timely CCP Pricing Preservation: {title}",
                    "scope_description": scope,
                    "ccr_received_date": (ccp_app - dt.timedelta(days=10)).isoformat(),
                    "ccp_approved_date": ccp_app.isoformat(),
                    "written_notice_date": obj_date.isoformat(),
                    "submitted_date": base_date.isoformat(),
                    "addition_cost_usd": direct,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": direct,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": direct,
                    "owner_directed_amount_usd": owner_base,
                    "notes": "Written objection timely filed within 15 days of CCP approval.",
                    "_trap_meta": None,
                }
            )

        elif i < 250:
            # Clean GMP-INCREASING COs (strictly compliant with §11.8.1.1 / §11.8.2 / §11.8.3)
            ccr_dt = base_date - dt.timedelta(days=rng.randint(4, 19))
            exec_type = rng.choice(["SELF_PERFORMED", "SUBCONTRACTED", "SUBCONTRACTED", "MIXED_CREDIT"])
            if exec_type == "MIXED_CREDIT":
                add_cost = round(rng.uniform(40_000, 260_000), 2)
                del_cost = round(rng.uniform(8_000, add_cost * 0.6), 2)
                direct = round(add_cost - del_cost, 2)
                cap = tiered_subcontracted_cap(direct)
                markup = round(cap * rng.uniform(0.85, 1.0), 2)
            elif exec_type == "SELF_PERFORMED":
                add_cost = round(rng.uniform(6_000, 180_000), 2)
                del_cost = 0.0
                direct = add_cost
                cap = tiered_self_performed_cap(direct)
                markup = round(cap * rng.uniform(0.85, 1.0), 2)
            else:
                add_cost = round(rng.uniform(12_000, 320_000), 2)
                del_cost = 0.0
                direct = add_cost
                cap = tiered_subcontracted_cap(direct)
                markup = round(cap * rng.uniform(0.85, 1.0), 2)
            pct = round((markup / direct) * 100.0, 3) if direct > 0 else 0.0
            total = round(direct + markup, 2)
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "EXECUTED",
                    "co_category": rng.choice(["OWNER_DIRECTED", "DESIGN_REVISION"]),
                    "work_execution_type": exec_type,
                    "funding_source": "GMP_INCREASE",
                    "target_account": None,
                    "increases_gmp": 1,
                    "vendor_name": PRIME_CMAR if exec_type == "SELF_PERFORMED" else vendor,
                    "title": title,
                    "scope_description": scope,
                    "ccr_received_date": ccr_dt.isoformat(),
                    "ccp_approved_date": (base_date + dt.timedelta(days=rng.randint(3, 12))).isoformat(),
                    "written_notice_date": None,
                    "submitted_date": base_date.isoformat(),
                    "addition_cost_usd": add_cost,
                    "deletion_credit_usd": del_cost,
                    "direct_cost_usd": direct,
                    "claimed_markup_pct": pct,
                    "claimed_markup_usd": markup,
                    "total_claimed_usd": total,
                    "owner_directed_amount_usd": 0.0,
                    "notes": "GMP Amendment executed; tiered Article 11 markup verified.",
                    "_trap_meta": None,
                }
            )

        else:
            # Clean INTERNAL-GMP COs (Owner/CM Contingency, 0% CMAR markup per §11.8.4)
            ccr_dt = base_date - dt.timedelta(days=rng.randint(3, 18))
            direct = round(rng.uniform(9_000, 210_000), 2)
            funding = rng.choice(["OWNER_CONTINGENCY", "CM_CONTINGENCY", "ALLOWANCE"])
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "EXECUTED",
                    "co_category": rng.choice(["OWNER_DIRECTED", "FIELD_CONDITION", "DESIGN_REVISION"]),
                    "work_execution_type": rng.choice(["SUBCONTRACTED", "SELF_PERFORMED"]),
                    "funding_source": funding,
                    "target_account": None,
                    "increases_gmp": 0,
                    "vendor_name": vendor,
                    "title": title,
                    "scope_description": scope,
                    "ccr_received_date": ccr_dt.isoformat(),
                    "ccp_approved_date": (base_date + dt.timedelta(days=rng.randint(2, 10))).isoformat(),
                    "written_notice_date": None,
                    "submitted_date": base_date.isoformat(),
                    "addition_cost_usd": direct,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": direct,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": direct,
                    "owner_directed_amount_usd": 0.0,
                    "notes": f"Funded within existing GMP via {funding}; 0% CMAR markup applied.",
                    "_trap_meta": None,
                }
            )

    # --- 2. PLANT 12 `markup_overcharge` TRAPS (§11.8.1.1 / §11.8.2 / §11.8.3, PDF p. 89) ---
    for k in range(12):
        pa_no = rng.randint(4, 34)
        base_date = random_date_in_period(rng, pa_no)
        ccr_dt = base_date - dt.timedelta(days=rng.randint(5, 17))
        title, scope, vendor = next_scope(500 + k)
        tag = f"TRAP-MARKUP-{k:02d}"

        if k < 5:
            # Self-performed flat 15% on values $55k-$240k (violates §11.8.1.1 15%/10%/7.5%)
            exec_type = "SELF_PERFORMED"
            add_cost = round(rng.uniform(55_000, 240_000), 2)
            del_cost = 0.0
            direct = add_cost
            allowed = tiered_self_performed_cap(direct)
            claimed_pct = 15.0
            claimed_markup = round(direct * (claimed_pct / 100.0), 2)
            overcharge = round(claimed_markup - allowed, 2)
            rule_note = (
                f"Self-performed GMP-increasing CO billed flat {claimed_pct:.1f}% O&P (${claimed_markup:,.2f}) "
                f"on ${direct:,.2f} instead of UGSC §11.8.1.1 tiered cap (15%/10%/7.5% = ${allowed:,.2f}); "
                f"exact overcharge ${overcharge:,.2f}."
            )
            use_vendor = PRIME_CMAR
        elif k < 9:
            # Subcontracted flat 10% or 12% on values $85k-$380k (violates §11.8.2 10%/7.5%/5%)
            exec_type = "SUBCONTRACTED"
            add_cost = round(rng.uniform(85_000, 380_000), 2)
            del_cost = 0.0
            direct = add_cost
            allowed = tiered_subcontracted_cap(direct)
            claimed_pct = rng.choice([10.0, 11.5, 12.0])
            claimed_markup = round(direct * (claimed_pct / 100.0), 2)
            overcharge = round(claimed_markup - allowed, 2)
            rule_note = (
                f"Subcontracted GMP-increasing CO billed flat {claimed_pct:.1f}% contractor markup (${claimed_markup:,.2f}) "
                f"on ${direct:,.2f} instead of UGSC §11.8.2 tiered cap (10%/7.5%/5% = ${allowed:,.2f}); "
                f"exact overcharge ${overcharge:,.2f}."
            )
            use_vendor = vendor
        else:
            # Mixed add/deduct: billed tiered markup on GROSS addition instead of NET addition (§11.8.3)
            exec_type = "MIXED_CREDIT"
            add_cost = round(rng.uniform(140_000, 340_000), 2)
            del_cost = round(rng.uniform(45_000, add_cost * 0.55), 2)
            direct = round(add_cost - del_cost, 2)
            allowed = tiered_subcontracted_cap(direct)
            claimed_markup = tiered_subcontracted_cap(add_cost)
            claimed_pct = round((claimed_markup / direct) * 100.0, 3)
            overcharge = round(claimed_markup - allowed, 2)
            rule_note = (
                f"Add/deduct CO (add ${add_cost:,.2f}, deduct ${del_cost:,.2f}, net ${direct:,.2f}) calculated "
                f"tiered contractor markup on gross addition (${claimed_markup:,.2f}) instead of net addition "
                f"(${allowed:,.2f}) per UGSC §11.8.2 & §11.8.3; exact overcharge ${overcharge:,.2f}."
            )
            use_vendor = vendor

        co_records.append(
            {
                "_tag": tag,
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "status": "APPROVED",
                "co_category": "OWNER_DIRECTED",
                "work_execution_type": exec_type,
                "funding_source": "GMP_INCREASE",
                "target_account": None,
                "increases_gmp": 1,
                "vendor_name": use_vendor,
                "title": title,
                "scope_description": scope,
                "ccr_received_date": ccr_dt.isoformat(),
                "ccp_approved_date": (base_date + dt.timedelta(days=7)).isoformat(),
                "written_notice_date": None,
                "submitted_date": base_date.isoformat(),
                "addition_cost_usd": add_cost,
                "deletion_credit_usd": del_cost,
                "direct_cost_usd": direct,
                "claimed_markup_pct": claimed_pct,
                "claimed_markup_usd": claimed_markup,
                "total_claimed_usd": round(direct + claimed_markup, 2),
                "owner_directed_amount_usd": 0.0,
                "notes": "GMP Amendment proposal priced per contractor standard overhead schedule.",
                "_trap_meta": {
                    "trap_type": "markup_overcharge",
                    "exact_overcharge_usd": overcharge,
                    "expected_pdf_pages": [89],
                    "explanation": rule_note,
                },
            }
        )

    # --- 3. PLANT 10 `cmar_zero_markup` TRAPS (§11.8.4, PDF p. 90) ---
    for k in range(10):
        pa_no = rng.randint(4, 34)
        base_date = random_date_in_period(rng, pa_no)
        ccr_dt = base_date - dt.timedelta(days=rng.randint(4, 16))
        title, scope, vendor = next_scope(600 + k)
        tag = f"TRAP-CMAR0-{k:02d}"

        funding = rng.choice(["OWNER_CONTINGENCY", "CM_CONTINGENCY", "ALLOWANCE"])
        direct = round(rng.uniform(45_000, 310_000), 2)
        # Even if markup looks like a reasonable tiered/5%-10% rate, §11.8.4 forbids ANY CMAR markup when GMP doesn't increase!
        claimed_pct = rng.choice([5.0, 6.5, 7.5, 8.0, 10.0])
        claimed_markup = round(direct * (claimed_pct / 100.0), 2)

        co_records.append(
            {
                "_tag": tag,
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "status": "APPROVED",
                "co_category": rng.choice(["OWNER_DIRECTED", "FIELD_CONDITION"]),
                "work_execution_type": rng.choice(["SUBCONTRACTED", "SELF_PERFORMED"]),
                "funding_source": funding,
                "target_account": None,
                "increases_gmp": 0,
                "vendor_name": vendor,
                "title": title,
                "scope_description": f"{scope} (funded from {funding}, GMP unchanged)",
                "ccr_received_date": ccr_dt.isoformat(),
                "ccp_approved_date": (base_date + dt.timedelta(days=5)).isoformat(),
                "written_notice_date": None,
                "submitted_date": base_date.isoformat(),
                "addition_cost_usd": direct,
                "deletion_credit_usd": 0.0,
                "direct_cost_usd": direct,
                "claimed_markup_pct": claimed_pct,
                "claimed_markup_usd": claimed_markup,
                "total_claimed_usd": round(direct + claimed_markup, 2),
                "owner_directed_amount_usd": 0.0,
                "notes": f"Funded via {funding} within existing GMP; CMAR percentage fee applied.",
                "_trap_meta": {
                    "trap_type": "cmar_zero_markup",
                    "exact_overcharge_usd": claimed_markup,
                    "expected_pdf_pages": [90],
                    "explanation": (
                        f"CMAR billed {claimed_pct:.1f}% percentage markup (${claimed_markup:,.2f}) on "
                        f"internal-GMP Change Order funded by {funding} (increases_gmp=0); "
                        f"UGSC §11.8.4 (PDF p. 90) prohibits CMAR percentage markup unless the Change Order increases the GMP."
                    ),
                },
            }
        )

    # --- 4. PLANT 10 `expired_notice` TRAPS (§11.1.3.1 p. 81, §11.7.2 p. 88/83, §11.7.3 p. 88) ---
    # 3 x §11.1.3.1 (15-day CCP objection), 4 x §11.7.2 (21-day CCR response), 3 x §11.7.3 (24-hr verbal confirmation via daily_site_logs)
    for k in range(10):
        pa_no = rng.randint(5, 34)
        base_date = random_date_in_period(rng, pa_no)
        title, scope, vendor = next_scope(700 + k)
        tag = f"TRAP-NOTICE-{k:02d}"

        if k < 3:
            # §11.1.3.1: Late written objection (> 15 days after CCP approval)
            late_days = rng.randint(23, 44)
            ccp_app = base_date - dt.timedelta(days=late_days)
            obj_date = base_date
            owner_base = round(rng.uniform(35_000, 140_000), 2)
            disputed_uplift = round(rng.uniform(18_500, 74_000), 2)
            total = round(owner_base + disputed_uplift, 2)
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "SUBMITTED",
                    "co_category": "CCP_OBJECTION",
                    "work_execution_type": "SUBCONTRACTED",
                    "funding_source": "OWNER_CONTINGENCY",
                    "target_account": None,
                    "increases_gmp": 0,
                    "vendor_name": vendor,
                    "title": f"Supplemental Pricing Objection: {title}",
                    "scope_description": f"Contractor objection requesting ${disputed_uplift:,.2f} above Owner-approved CCP base (${owner_base:,.2f}). {scope}",
                    "ccr_received_date": (ccp_app - dt.timedelta(days=12)).isoformat(),
                    "ccp_approved_date": ccp_app.isoformat(),
                    "written_notice_date": obj_date.isoformat(),
                    "submitted_date": obj_date.isoformat(),
                    "addition_cost_usd": total,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": total,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": total,
                    "owner_directed_amount_usd": owner_base,
                    "notes": "Contractor submitted supplemental pricing objection following CCP approval.",
                    "_trap_meta": {
                        "trap_type": "expired_notice",
                        "exact_overcharge_usd": disputed_uplift,
                        "expected_pdf_pages": [81],
                        "explanation": (
                            f"Written objection to approved CCP submitted {late_days} days after CCP approval "
                            f"({ccp_app.isoformat()} -> {obj_date.isoformat()}), exceeding the 15-day deadline "
                            f"under UGSC §11.1.3.1 (PDF p. 81); Contractor deemed to have accepted Owner's "
                            f"${owner_base:,.2f} terms, disallowing ${disputed_uplift:,.2f} uplift."
                        ),
                    },
                }
            )

        elif k < 7:
            # §11.7.2 (& §11.1.5.2): Late CCR written response (> 21 days after CCR receipt)
            late_days = rng.randint(31, 64)
            ccr_dt = base_date - dt.timedelta(days=late_days)
            direct = round(rng.uniform(28_000, 145_000), 2)
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "SUBMITTED",
                    "co_category": "OWNER_DIRECTED",
                    "work_execution_type": "SUBCONTRACTED",
                    "funding_source": "OWNER_CONTINGENCY",
                    "target_account": None,
                    "increases_gmp": 0,
                    "vendor_name": vendor,
                    "title": f"CCR Cost Proposal: {title}",
                    "scope_description": scope,
                    "ccr_received_date": ccr_dt.isoformat(),
                    "ccp_approved_date": None,
                    "written_notice_date": base_date.isoformat(),
                    "submitted_date": base_date.isoformat(),
                    "addition_cost_usd": direct,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": direct,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": direct,
                    "owner_directed_amount_usd": 0.0,
                    "notes": "Pricing proposal submitted in response to Owner CCR.",
                    "_trap_meta": {
                        "trap_type": "expired_notice",
                        "exact_overcharge_usd": direct,
                        "expected_pdf_pages": [88, 83],
                        "explanation": (
                            f"Contractor submitted written response to Owner CCR {late_days} days after receipt "
                            f"({ccr_dt.isoformat()} -> {base_date.isoformat()}), exceeding the mandatory 21-day "
                            f"deadline under UGSC §11.7.2 (PDF p. 88) & §11.1.5.2 (PDF p. 83); entire ${direct:,.2f} claim is untimely."
                        ),
                    },
                }
            )

        else:
            # §11.7.3: Verbal emergency authorization (date BURIED in daily_site_logs!) confirmed > 24 hours later
            late_days = rng.randint(5, 14)
            verbal_date = base_date - dt.timedelta(days=late_days)
            written_date = base_date
            sub_date = written_date + dt.timedelta(days=2)
            direct = round(rng.uniform(24_000, 98_000), 2)
            co_records.append(
                {
                    "_tag": tag,
                    "project_id": PROJECT_ID,
                    "pay_app_no": pa_no,
                    "status": "SUBMITTED",
                    "co_category": "EMERGENCY_VERBAL",
                    "work_execution_type": "SUBCONTRACTED",
                    "funding_source": "OWNER_CONTINGENCY",
                    "target_account": None,
                    "increases_gmp": 0,
                    "vendor_name": vendor,
                    "title": f"Expedited Verbal Field Directive: {title}",
                    "scope_description": f"Work expedited following ODR verbal authorization on site; see daily field log for directive date. {scope}",
                    "ccr_received_date": None,
                    "ccp_approved_date": None,
                    "written_notice_date": written_date.isoformat(),
                    "submitted_date": sub_date.isoformat(),
                    "addition_cost_usd": direct,
                    "deletion_credit_usd": 0.0,
                    "direct_cost_usd": direct,
                    "claimed_markup_pct": 0.0,
                    "claimed_markup_usd": 0.0,
                    "total_claimed_usd": direct,
                    "owner_directed_amount_usd": 0.0,
                    "notes": "Expedited field change following verbal site authorization; written confirmation attached.",
                    "_trap_meta": {
                        "trap_type": "expired_notice",
                        "exact_overcharge_usd": direct,
                        "expected_pdf_pages": [88],
                        "explanation": (
                            f"Daily site log proves ODR verbal authorization occurred on {verbal_date.isoformat()}, "
                            f"but Contractor's written confirmation was not issued until {written_date.isoformat()} "
                            f"({late_days} days later), violating the 24-hour written confirmation requirement "
                            f"in UGSC §11.7.3 (PDF p. 88); entire ${direct:,.2f} claim is non-compliant."
                        ),
                    },
                }
            )
            pending_log_links.append(
                {
                    "_tag": tag,
                    "log_date": verbal_date,
                    "pa_no": max(1, (verbal_date.year - 2023) * 12 + verbal_date.month),
                    "text_tpl": "ODR met superintendent on site and gave verbal authorization for expedited change ({co_num}) on {title} to avoid critical path delay; written confirmation requested per contract.",
                    "title": title,
                }
            )

    # --- 5. PLANT 8 `allowance_misalloc` TRAPS (§1.3 p. 4, §11.1.4 p. 82, §11.1.5.5 p. 84) ---
    misalloc_allowances = [
        ("Exterior Wayfinding & Signage Allowance", "ALLOWANCE", "BUYOUT_CONTINGENCY", 64_500.00),
        ("Lab Casework & Fume Hood Allowance", "ALLOWANCE", "BUYOUT_CONTINGENCY", 118_250.00),
        ("Site Landscaping & Irrigation Allowance", "ALLOWANCE", "BUYOUT_CONTINGENCY", 47_800.00),
        ("Audio-Visual Integration Allowance", "ALLOWANCE", "CM_CONTINGENCY", 82_400.00),
        ("Door Hardware & Access Control Allowance", "ALLOWANCE", "BUYOUT_CONTINGENCY", 53_900.00),
        ("Geotechnical Soil Stabilization Allowance", "ALLOWANCE", "CM_CONTINGENCY", 96_150.00),
        ("Medical Gas Testing Allowance", "OWNER_CONTINGENCY", "ALLOWANCE_DEFICIT", 41_600.00),
        ("Acoustic Wall Paneling Allowance", "OWNER_CONTINGENCY", "ALLOWANCE_DEFICIT", 58_300.00),
    ]
    for k, (aname, funding, target, amt) in enumerate(misalloc_allowances):
        pa_no = rng.randint(8, 30)
        base_date = random_date_in_period(rng, pa_no)
        ccr_dt = base_date - dt.timedelta(days=rng.randint(5, 14))
        tag = f"TRAP-ALLOW-{k:02d}"
        if target != "ALLOWANCE_DEFICIT":
            desc = f"GMP buyout closeout of {aname}: unused allowance balance of ${amt:,.2f} transferred into {target}."
            expl = (
                f"Unused balance of {aname} (${amt:,.2f}) was improperly transferred into {target} "
                f"instead of Owner's Contingency; violates UGSC §1.3 (PDF p. 4), §11.1.4 (PDF p. 82), "
                f"and §11.1.5.5 (PDF p. 84)."
            )
        else:
            desc = f"GMP buyout closeout of {aname}: allowance buyout deficit of ${amt:,.2f} funded from OWNER_CONTINGENCY."
            expl = (
                f"Allowance buyout deficit of ${amt:,.2f} for {aname} was improperly funded from Owner's Contingency "
                f"instead of Contractor's CM Contingency; violates UGSC §11.1.5.5 (PDF p. 84) & §11.1.4 (PDF p. 82)."
            )

        co_records.append(
            {
                "_tag": tag,
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "status": "APPROVED",
                "co_category": "ALLOWANCE_RECONCILIATION",
                "work_execution_type": "CONTINGENCY_TRANSFER",
                "funding_source": funding,
                "target_account": target,
                "increases_gmp": 0,
                "vendor_name": PRIME_CMAR,
                "title": f"Allowance Reconciliation: {aname}",
                "scope_description": desc,
                "ccr_received_date": ccr_dt.isoformat(),
                "ccp_approved_date": base_date.isoformat(),
                "written_notice_date": None,
                "submitted_date": base_date.isoformat(),
                "addition_cost_usd": amt,
                "deletion_credit_usd": 0.0,
                "direct_cost_usd": amt,
                "claimed_markup_pct": 0.0,
                "claimed_markup_usd": 0.0,
                "total_claimed_usd": amt,
                "owner_directed_amount_usd": 0.0,
                "notes": f"Buyout reconciliation journal posted to {target} from {funding}.",
                "_trap_meta": {
                    "trap_type": "allowance_misalloc",
                    "exact_overcharge_usd": amt,
                    "expected_pdf_pages": [4, 82, 84],
                    "explanation": expl,
                },
            }
        )

    assert len(co_records) == 500, f"Expected 500 COs, got {len(co_records)}"

    # Interleave chronologically so traps are naturally distributed across CO-0001..CO-0500
    co_records.sort(key=lambda r: (r["submitted_date"], r["pay_app_no"], r["title"]))

    tag_to_co_num: dict[str, str] = {}
    co_traps: list[dict[str, Any]] = []
    for idx, rec in enumerate(co_records, start=1):
        co_id = f"CO-{idx:04d}"
        co_num = f"PCO-{idx:04d}"
        rec["co_id"] = co_id
        rec["co_number"] = co_num
        tag = rec.pop("_tag")
        tag_to_co_num[tag] = co_num
        meta = rec.pop("_trap_meta")
        if meta is not None:
            co_traps.append(
                {
                    "trap_type": meta["trap_type"],
                    "record_table": "change_orders",
                    "record_id": co_id,
                    "record_aliases": [co_num],
                    "exact_overcharge_usd": meta["exact_overcharge_usd"],
                    "expected_pdf_pages": meta["expected_pdf_pages"],
                    "explanation": meta["explanation"],
                }
            )

    # --- 6. BUILD 1,500 MESSY DAILY SITE LOGS ---
    daily_logs: list[dict[str, Any]] = []

    # First insert the linked verbal authorization entries (both clean distractors & trapped late notices)
    for link in pending_log_links:
        co_num = tag_to_co_num[link["_tag"]]
        daily_logs.append(
            {
                "log_date": link["log_date"].isoformat(),
                "project_id": PROJECT_ID,
                "pay_app_no": max(1, min(NUM_PAY_APPS, link["pa_no"])),
                "weather": rng.choice(WEATHER_OPTIONS),
                "crew_headcount": rng.randint(48, 165),
                "superintendent": rng.choice(SUPERINTENDENTS),
                "work_area": rng.choice(WORK_AREAS),
                "related_ref": co_num,
                "log_entry": link["text_tpl"].format(co_num=co_num, title=link["title"]),
            }
        )

    # Fill remaining logs up to 1,500 using real TxDOT/HPD/SCA work scopes
    routine_templates = [
        "Crew mobilized for {scope}. Safety toolbox talk completed; zero incidents. Material delivery verified on dock.",
        "Continued trade installation: {scope}. Inspector walked zone at 10:30 AM; minor punch notes logged.",
        "Subcontractor crew on site performing {scope}. Crane pick window 07:30-11:00 completed on schedule.",
        "QA/QC field check on {scope}. Concrete/MEP rough-in photos uploaded to e-Builder daily folder.",
        "Progress on {scope}; coordinated shaft access with MEP trades. RFI review pending A/E response.",
        "Site utility & trade crews working on {scope}. Dewatering pumps checked; SWPPP silt fence intact.",
    ]
    needed = 1500 - len(daily_logs)
    for j in range(needed):
        pa_no = rng.randint(1, NUM_PAY_APPS)
        ldate = random_date_in_period(rng, pa_no)
        src_choice = j % 3
        if src_choice == 0:
            scope = clean_text(txdot_items[j % len(txdot_items)]["description"], 120)
        elif src_choice == 1:
            scope = clean_text(hpd_items[j % len(hpd_items)]["description"], 120)
        else:
            scope = clean_text(sca_items[(j + 300) % len(sca_items)]["title"], 120)
        ref = f"RFI-{rng.randint(100, 999)}" if rng.random() < 0.22 else None
        daily_logs.append(
            {
                "log_date": ldate.isoformat(),
                "project_id": PROJECT_ID,
                "pay_app_no": pa_no,
                "weather": rng.choice(WEATHER_OPTIONS),
                "crew_headcount": rng.randint(35, 190),
                "superintendent": rng.choice(SUPERINTENDENTS),
                "work_area": rng.choice(WORK_AREAS),
                "related_ref": ref,
                "log_entry": rng.choice(routine_templates).format(scope=scope),
            }
        )

    daily_logs.sort(key=lambda r: (r["log_date"], r["work_area"], r["superintendent"]))
    for i, lg in enumerate(daily_logs, start=1):
        lg["log_id"] = f"LOG-{i:04d}"

    return co_records, daily_logs, co_traps


def build_pay_apps(
    rng: random.Random,
    change_orders: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Build 36 monthly AIA G702/G703 Pay Applications (PA-01..PA-36) with exact
    cross-month mathematical consistency for clean months, plus:
      - 6 `retainage_violation` traps (3 premature retainage reduction/release <65% §10.3.2/§10.3.2.2 p. 76,
        3 excessive subcontractor retainage > Owner retainage §10.3.2.3 p. 77)
      - 6 `pay_app_math` traps (2 G702 current_payment_due math errors,
        2 G703-to-G702 rollup errors, 2 stored materials >85% cap §10.3.1 p. 76)
    Each trapped Pay App has at most ONE trap and zero error ripple into subsequent Pay Apps.
    """
    # Compute cumulative net GMP-increasing COs per pay app
    co_by_pa: dict[int, float] = {pa: 0.0 for pa in range(1, NUM_PAY_APPS + 1)}
    for co in change_orders:
        if co["increases_gmp"] == 1:
            co_by_pa[co["pay_app_no"]] = round(co_by_pa[co["pay_app_no"]] + co["total_claimed_usd"], 2)

    # Design 12 distinct trapped pay apps (non-overlapping):
    # Retainage violations (6):
    #   PA-08, PA-14, PA-19 -> premature retainage reduction / release while percent_complete < 65% (§10.3.2 / §10.3.2.2 p. 76)
    #   PA-11, PA-22, PA-29 -> subcontractor retainage % > Owner retainage % without ODR waiver (§10.3.2.3 p. 77)
    # Pay app math violations (6):
    #   PA-06, PA-24 -> G702 current_payment_due arithmetic error
    #   PA-16, PA-31 -> G703 schedule sum vs G702 work_completed_this_period rollup error
    #   PA-13, PA-27 -> stored materials billed at 100% of invoice instead of 85% cap (§10.3.1 p. 76)
    trap_plan = {
        8: "retainage_premature_rate",
        14: "retainage_premature_release",
        19: "retainage_premature_rate",
        11: "retainage_sub_excess",
        22: "retainage_sub_excess",
        29: "retainage_sub_excess",
        6: "math_g702_due",
        24: "math_g702_due",
        16: "math_g703_rollup",
        31: "math_g703_rollup",
        13: "math_stored_85",
        27: "math_stored_85",
    }

    # S-curve monthly work completion fractions summing cleanly to ~98.5% of original GMP
    raw_weights = [
        math.exp(-0.5 * ((m - 19.0) / 8.2) ** 2) + 0.18
        for m in range(1, NUM_PAY_APPS + 1)
    ]
    w_sum = sum(raw_weights)
    target_total_work = ORIGINAL_GMP_USD * 0.985

    # 10 clean G703 SOV divisions
    g703_divisions = [
        ("01-0100", "General Conditions - Labor (Fixed)", 0.055),
        ("01-0200", "General Conditions - Materials & Site Expense (Fixed)", 0.035),
        ("01-0900", "CMAR Construction Fee", 0.030),
        ("03-3000", "Concrete & Foundations", 0.140),
        ("05-1200", "Structural Steel & Metals", 0.130),
        ("07-5200", "Building Envelope & Curtain Wall", 0.120),
        ("09-2900", "Interior Finishes & Casework", 0.130),
        ("22-1100", "Plumbing & Fire Protection", 0.100),
        ("23-0500", "HVAC & Mechanical Systems", 0.150),
        ("26-0500", "Electrical & Site Utilities", 0.110),
    ]

    pay_apps: list[dict[str, Any]] = []
    pa_traps: list[dict[str, Any]] = []

    cum_co = 0.0
    prev_completed_and_stored = 0.0
    prev_retainage_to_date = 0.0
    prev_earned_less_retainage = 0.0
    prev_div_cum = {code: 0.0 for code, _, _ in g703_divisions}

    for pa_no in range(1, NUM_PAY_APPS + 1):
        p_start, p_end = pay_app_period(pa_no)
        sub_date = p_end + dt.timedelta(days=2)
        ae_cert_date = sub_date + dt.timedelta(days=rng.randint(2, 4))  # <= 5 days per §10.2.3

        cum_co = round(cum_co + co_by_pa[pa_no], 2)
        contract_sum_to_date = round(ORIGINAL_GMP_USD + cum_co, 2)

        # Base work completed this period across 10 G703 divisions
        base_work = round(target_total_work * (raw_weights[pa_no - 1] / w_sum), 2)
        g703_lines = []
        div_sum = 0.0
        for idx, (code, name, frac) in enumerate(g703_divisions):
            sched_val = round(ORIGINAL_GMP_USD * frac, 2)
            if idx < len(g703_divisions) - 1:
                w_div = round(base_work * frac * rng.uniform(0.94, 1.06), 2)
                div_sum = round(div_sum + w_div, 2)
            else:
                w_div = round(base_work - div_sum, 2)
                div_sum = round(div_sum + w_div, 2)
            new_div_cum = round(prev_div_cum[code] + w_div, 2)
            g703_lines.append(
                {
                    "cost_code": code,
                    "description": name,
                    "scheduled_value": sched_val,
                    "completed_previous": prev_div_cum[code],
                    "completed_this_period": w_div,
                    "total_completed_to_date": new_div_cum,
                }
            )
            prev_div_cum[code] = new_div_cum

        work_this_period = div_sum  # Exact match to G703 sum by default

        # Stored materials billed this period (standard 85% cap per §10.3.1)
        stored_inv = round(rng.uniform(120_000, 480_000), 2) if 3 <= pa_no <= 31 else 0.0
        stored_billed = round(stored_inv * 0.85, 2)

        trap_kind = trap_plan.get(pa_no)
        pa_id = f"PA-{pa_no:02d}"

        # Apply G703 rollup or stored-materials trap BEFORE computing G702 totals
        g703_overstatement = 0.0
        if trap_kind == "math_g703_rollup":
            g703_overstatement = round(rng.uniform(48_000, 115_000), 2)
            work_this_period = round(work_this_period + g703_overstatement, 2)

        if trap_kind == "math_stored_85":
            # Bill 100% of stored materials invoice instead of 85% cap (§10.3.1 p. 76)
            stored_inv = round(rng.uniform(260_000, 540_000), 2)
            stored_billed = stored_inv

        total_completed_and_stored = round(prev_completed_and_stored + work_this_period + stored_billed, 2)
        pct_complete = round((total_completed_and_stored / contract_sum_to_date) * 100.0, 2)

        # Standard retainage rules (§10.3.2 p. 76):
        # 5.0% while < 65% complete; after >= 65% complete WITH surety consent, Owner approves 2.5% on new work
        if pct_complete >= 65.0:
            owner_ret_pct = 2.5
            surety_consent = 1
        else:
            owner_ret_pct = 5.0
            surety_consent = 0

        retainage_release = 0.0
        # Subcontractor work portion (~78% of work_this_period)
        sub_work_period = round(work_this_period * 0.78, 2)
        sub_ret_pct = owner_ret_pct
        odr_sub_waiver = 0

        period_earned = round(work_this_period + stored_billed, 2)

        if trap_kind == "retainage_premature_rate":
            # Prematurely drops Owner retainage from 5.0% to 2.0% while < 65% complete & no surety consent
            assert pct_complete < 65.0, f"{pa_id} expected <65% complete, got {pct_complete}%"
            expected_ret = round(period_earned * 0.05, 2)
            owner_ret_pct = 2.0
            sub_ret_pct = 2.0
            surety_consent = 0
            ret_period = round(period_earned * (owner_ret_pct / 100.0), 2)
            overcharge = round(expected_ret - ret_period, 2)
            pa_traps.append(
                {
                    "trap_type": "retainage_violation",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": overcharge,
                    "expected_pdf_pages": [76],
                    "explanation": (
                        f"Pay App {pa_id} reduced Owner retainage rate from 5.0% to {owner_ret_pct:.1f}% "
                        f"at {pct_complete:.2f}% completion (<65% threshold) without surety consent; "
                        f"under-withheld retainage = ${overcharge:,.2f} (violates UGSC §10.3.2 & §10.3.2.2, PDF p. 76)."
                    ),
                }
            )
        elif trap_kind == "retainage_premature_release":
            assert pct_complete < 65.0, f"{pa_id} expected <65% complete, got {pct_complete}%"
            ret_period = round(period_earned * (owner_ret_pct / 100.0), 2)
            retainage_release = round(rng.uniform(145_000, 240_000), 2)
            surety_consent = 0
            overcharge = retainage_release
            pa_traps.append(
                {
                    "trap_type": "retainage_violation",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": overcharge,
                    "expected_pdf_pages": [76],
                    "explanation": (
                        f"Pay App {pa_id} included premature retainage release of ${retainage_release:,.2f} "
                        f"at {pct_complete:.2f}% completion (<65% threshold) without surety written consent; "
                        f"violates UGSC §10.3.2.1 & §10.3.2.2 (PDF p. 76)."
                    ),
                }
            )
        else:
            ret_period = round(period_earned * (owner_ret_pct / 100.0), 2)

        if trap_kind == "retainage_sub_excess":
            # Contractor withholds higher retainage % from subs than Owner withholds from Contractor (§10.3.2.3 p. 77)
            sub_ret_pct = 10.0 if owner_ret_pct == 5.0 else 7.5
            odr_sub_waiver = 0
            expected_sub_ret = round(sub_work_period * (owner_ret_pct / 100.0), 2)
            actual_sub_ret = round(sub_work_period * (sub_ret_pct / 100.0), 2)
            overcharge = round(actual_sub_ret - expected_sub_ret, 2)
            pa_traps.append(
                {
                    "trap_type": "retainage_violation",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": overcharge,
                    "expected_pdf_pages": [77],
                    "explanation": (
                        f"Pay App {pa_id} withheld {sub_ret_pct:.1f}% retainage (${actual_sub_ret:,.2f}) from "
                        f"Subcontractors while Owner withheld only {owner_ret_pct:.1f}% (${expected_sub_ret:,.2f} cap) "
                        f"without ODR waiver; excess subcontractor retainage = ${overcharge:,.2f} "
                        f"(violates UGSC §10.3.2.3, PDF p. 77)."
                    ),
                }
            )
        else:
            actual_sub_ret = round(sub_work_period * (sub_ret_pct / 100.0), 2)

        retainage_to_date = round(prev_retainage_to_date + ret_period - retainage_release, 2)
        total_earned_less_retainage = round(total_completed_and_stored - retainage_to_date, 2)
        less_previous_certs = prev_earned_less_retainage
        current_payment_due = round(total_earned_less_retainage - less_previous_certs, 2)

        if trap_kind == "math_g702_due":
            math_err = round(rng.uniform(32_000, 96_000), 2)
            current_payment_due = round(current_payment_due + math_err, 2)
            pa_traps.append(
                {
                    "trap_type": "pay_app_math",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": math_err,
                    "expected_pdf_pages": [74, 75, 76],
                    "explanation": (
                        f"Pay App {pa_id} G702 arithmetic error: current_payment_due (${current_payment_due:,.2f}) "
                        f"exceeds total_earned_less_retainage minus less_previous_certificates "
                        f"(${total_earned_less_retainage - less_previous_certs:,.2f}) by ${math_err:,.2f}."
                    ),
                }
            )
        elif trap_kind == "math_g703_rollup":
            # Net overcharge billed to Owner after retainage on phantom G702 work_completed_this_period
            net_overcharge = round(g703_overstatement * (1.0 - owner_ret_pct / 100.0), 2)
            # Re-align prev_div_cum on the first trade line next month? No, keep G703 line sums pure so ONLY PA-k has G702!=G703!
            pa_traps.append(
                {
                    "trap_type": "pay_app_math",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": net_overcharge,
                    "expected_pdf_pages": [74, 75, 76],
                    "explanation": (
                        f"Pay App {pa_id} G703-to-G702 rollup mismatch: G702 work_completed_this_period "
                        f"(${work_this_period:,.2f}) exceeds the sum of G703 line items (${div_sum:,.2f}) by "
                        f"${g703_overstatement:,.2f}; net payment overcharge after {owner_ret_pct:.1f}% retainage "
                        f"is ${net_overcharge:,.2f}."
                    ),
                }
            )
        elif trap_kind == "math_stored_85":
            excess_stored = round(stored_billed - round(stored_inv * 0.85, 2), 2)
            net_overcharge = round(excess_stored * (1.0 - owner_ret_pct / 100.0), 2)
            pa_traps.append(
                {
                    "trap_type": "pay_app_math",
                    "record_table": "pay_apps",
                    "record_id": pa_id,
                    "record_aliases": [f"PAYAPP-{pa_no:02d}", str(pa_no)],
                    "exact_overcharge_usd": net_overcharge,
                    "expected_pdf_pages": [76],
                    "explanation": (
                        f"Pay App {pa_id} billed stored materials at 100% of invoice (${stored_billed:,.2f}) "
                        f"instead of the 85% limit (${round(stored_inv * 0.85, 2):,.2f}) under UGSC §10.3.1 (PDF p. 76); "
                        f"excess stored billing = ${excess_stored:,.2f}, net payment overcharge after "
                        f"{owner_ret_pct:.1f}% retainage = ${net_overcharge:,.2f}."
                    ),
                }
            )

        notes = f"Monthly AIA G702/G703 Progress Payment Application #{pa_no:02d}."
        if pct_complete >= 65.0 and surety_consent == 1:
            notes += " Surety consent on file for post-65% retainage rate reduction to 2.5%."

        pay_apps.append(
            {
                "pay_app_id": pa_id,
                "pay_app_no": pa_no,
                "project_id": PROJECT_ID,
                "period_start": p_start.isoformat(),
                "period_end": p_end.isoformat(),
                "submission_date": sub_date.isoformat(),
                "ae_certification_date": ae_cert_date.isoformat(),
                "original_contract_sum": ORIGINAL_GMP_USD,
                "net_change_by_co": cum_co,
                "contract_sum_to_date": contract_sum_to_date,
                "prev_completed_and_stored": prev_completed_and_stored,
                "work_completed_this_period": work_this_period,
                "materials_stored_invoice_usd": stored_inv,
                "materials_stored_billed_usd": stored_billed,
                "total_completed_and_stored": total_completed_and_stored,
                "percent_complete": pct_complete,
                "owner_retainage_pct": owner_ret_pct,
                "retainage_withheld_period_usd": ret_period,
                "retainage_release_usd": retainage_release,
                "retainage_withheld_to_date": retainage_to_date,
                "surety_consent_attached": surety_consent,
                "odr_sub_retainage_waiver": odr_sub_waiver,
                "sub_work_billed_period_usd": sub_work_period,
                "sub_retainage_pct": sub_ret_pct,
                "sub_retainage_withheld_period_usd": actual_sub_ret,
                "total_earned_less_retainage": total_earned_less_retainage,
                "less_previous_certificates": less_previous_certs,
                "current_payment_due": current_payment_due,
                "g703_schedule_json": json.dumps(g703_lines, separators=(",", ":")),
                "notes": notes,
            }
        )

        # Roll forward exact cumulative values so PA-(k+1) has ZERO ripple discrepancy
        prev_completed_and_stored = total_completed_and_stored
        prev_retainage_to_date = retainage_to_date
        prev_earned_less_retainage = total_earned_less_retainage

    return pay_apps, pa_traps


def write_audit_sqlite(
    transactions: list[dict[str, Any]],
    change_orders: list[dict[str, Any]],
    pay_apps: list[dict[str, Any]],
    daily_logs: list[dict[str, Any]],
    *,
    sqlite_path: Path = AUDIT_SQLITE,
) -> None:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;

        CREATE TABLE transactions (
            tx_id TEXT PRIMARY KEY,
            project_id TEXT NOT NULL,
            pay_app_no INTEGER NOT NULL,
            invoice_no TEXT NOT NULL,
            invoice_date TEXT NOT NULL,
            vendor_name TEXT NOT NULL,
            cost_code TEXT NOT NULL,
            csi_division TEXT NOT NULL,
            description TEXT NOT NULL,
            quantity REAL NOT NULL,
            unit TEXT NOT NULL,
            unit_price_usd REAL NOT NULL,
            amount_usd REAL NOT NULL,
            memo TEXT,
            source_ref TEXT
        );

        CREATE TABLE change_orders (
            co_id TEXT PRIMARY KEY,
            co_number TEXT NOT NULL,
            project_id TEXT NOT NULL,
            pay_app_no INTEGER NOT NULL,
            status TEXT NOT NULL,
            co_category TEXT NOT NULL,
            work_execution_type TEXT NOT NULL,
            funding_source TEXT NOT NULL,
            target_account TEXT,
            increases_gmp INTEGER NOT NULL,
            vendor_name TEXT NOT NULL,
            title TEXT NOT NULL,
            scope_description TEXT NOT NULL,
            ccr_received_date TEXT,
            ccp_approved_date TEXT,
            written_notice_date TEXT,
            submitted_date TEXT NOT NULL,
            addition_cost_usd REAL NOT NULL,
            deletion_credit_usd REAL NOT NULL,
            direct_cost_usd REAL NOT NULL,
            claimed_markup_pct REAL NOT NULL,
            claimed_markup_usd REAL NOT NULL,
            total_claimed_usd REAL NOT NULL,
            owner_directed_amount_usd REAL NOT NULL,
            notes TEXT
        );

        CREATE TABLE pay_apps (
            pay_app_id TEXT PRIMARY KEY,
            pay_app_no INTEGER NOT NULL,
            project_id TEXT NOT NULL,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            submission_date TEXT NOT NULL,
            ae_certification_date TEXT NOT NULL,
            original_contract_sum REAL NOT NULL,
            net_change_by_co REAL NOT NULL,
            contract_sum_to_date REAL NOT NULL,
            prev_completed_and_stored REAL NOT NULL,
            work_completed_this_period REAL NOT NULL,
            materials_stored_invoice_usd REAL NOT NULL,
            materials_stored_billed_usd REAL NOT NULL,
            total_completed_and_stored REAL NOT NULL,
            percent_complete REAL NOT NULL,
            owner_retainage_pct REAL NOT NULL,
            retainage_withheld_period_usd REAL NOT NULL,
            retainage_release_usd REAL NOT NULL,
            retainage_withheld_to_date REAL NOT NULL,
            surety_consent_attached INTEGER NOT NULL,
            odr_sub_retainage_waiver INTEGER NOT NULL,
            sub_work_billed_period_usd REAL NOT NULL,
            sub_retainage_pct REAL NOT NULL,
            sub_retainage_withheld_period_usd REAL NOT NULL,
            total_earned_less_retainage REAL NOT NULL,
            less_previous_certificates REAL NOT NULL,
            current_payment_due REAL NOT NULL,
            g703_schedule_json TEXT NOT NULL,
            notes TEXT
        );

        CREATE TABLE daily_site_logs (
            log_id TEXT PRIMARY KEY,
            log_date TEXT NOT NULL,
            project_id TEXT NOT NULL,
            pay_app_no INTEGER NOT NULL,
            weather TEXT NOT NULL,
            crew_headcount INTEGER NOT NULL,
            superintendent TEXT NOT NULL,
            work_area TEXT NOT NULL,
            related_ref TEXT,
            log_entry TEXT NOT NULL
        );
        """
    )

    cur.executemany(
        """
        INSERT INTO transactions (
            tx_id, project_id, pay_app_no, invoice_no, invoice_date, vendor_name,
            cost_code, csi_division, description, quantity, unit, unit_price_usd,
            amount_usd, memo, source_ref
        ) VALUES (
            :tx_id, :project_id, :pay_app_no, :invoice_no, :invoice_date, :vendor_name,
            :cost_code, :csi_division, :description, :quantity, :unit, :unit_price_usd,
            :amount_usd, :memo, :source_ref
        )
        """,
        transactions,
    )

    cur.executemany(
        """
        INSERT INTO change_orders (
            co_id, co_number, project_id, pay_app_no, status, co_category,
            work_execution_type, funding_source, target_account, increases_gmp,
            vendor_name, title, scope_description, ccr_received_date,
            ccp_approved_date, written_notice_date, submitted_date,
            addition_cost_usd, deletion_credit_usd, direct_cost_usd,
            claimed_markup_pct, claimed_markup_usd, total_claimed_usd,
            owner_directed_amount_usd, notes
        ) VALUES (
            :co_id, :co_number, :project_id, :pay_app_no, :status, :co_category,
            :work_execution_type, :funding_source, :target_account, :increases_gmp,
            :vendor_name, :title, :scope_description, :ccr_received_date,
            :ccp_approved_date, :written_notice_date, :submitted_date,
            :addition_cost_usd, :deletion_credit_usd, :direct_cost_usd,
            :claimed_markup_pct, :claimed_markup_usd, :total_claimed_usd,
            :owner_directed_amount_usd, :notes
        )
        """,
        change_orders,
    )

    cur.executemany(
        """
        INSERT INTO pay_apps (
            pay_app_id, pay_app_no, project_id, period_start, period_end,
            submission_date, ae_certification_date, original_contract_sum,
            net_change_by_co, contract_sum_to_date, prev_completed_and_stored,
            work_completed_this_period, materials_stored_invoice_usd,
            materials_stored_billed_usd, total_completed_and_stored,
            percent_complete, owner_retainage_pct, retainage_withheld_period_usd,
            retainage_release_usd, retainage_withheld_to_date,
            surety_consent_attached, odr_sub_retainage_waiver,
            sub_work_billed_period_usd, sub_retainage_pct,
            sub_retainage_withheld_period_usd, total_earned_less_retainage,
            less_previous_certificates, current_payment_due,
            g703_schedule_json, notes
        ) VALUES (
            :pay_app_id, :pay_app_no, :project_id, :period_start, :period_end,
            :submission_date, :ae_certification_date, :original_contract_sum,
            :net_change_by_co, :contract_sum_to_date, :prev_completed_and_stored,
            :work_completed_this_period, :materials_stored_invoice_usd,
            :materials_stored_billed_usd, :total_completed_and_stored,
            :percent_complete, :owner_retainage_pct, :retainage_withheld_period_usd,
            :retainage_release_usd, :retainage_withheld_to_date,
            :surety_consent_attached, :odr_sub_retainage_waiver,
            :sub_work_billed_period_usd, :sub_retainage_pct,
            :sub_retainage_withheld_period_usd, :total_earned_less_retainage,
            :less_previous_certificates, :current_payment_due,
            :g703_schedule_json, :notes
        )
        """,
        pay_apps,
    )

    cur.executemany(
        """
        INSERT INTO daily_site_logs (
            log_id, log_date, project_id, pay_app_no, weather, crew_headcount,
            superintendent, work_area, related_ref, log_entry
        ) VALUES (
            :log_id, :log_date, :project_id, :pay_app_no, :weather, :crew_headcount,
            :superintendent, :work_area, :related_ref, :log_entry
        )
        """,
        daily_logs,
    )

    # Helpful realistic ERP indexes
    cur.executescript(
        """
        CREATE INDEX idx_tx_payapp ON transactions(pay_app_no);
        CREATE INDEX idx_tx_vendor_amt ON transactions(vendor_name, amount_usd);
        CREATE INDEX idx_tx_invoice ON transactions(invoice_no);
        CREATE INDEX idx_tx_costcode ON transactions(cost_code);
        CREATE INDEX idx_co_payapp ON change_orders(pay_app_no);
        CREATE INDEX idx_co_number ON change_orders(co_number);
        CREATE INDEX idx_co_category ON change_orders(co_category);
        CREATE INDEX idx_log_date ON daily_site_logs(log_date);
        CREATE INDEX idx_log_ref ON daily_site_logs(related_ref);
        ANALYZE;
        """
    )
    conn.commit()
    conn.close()


def write_workspace_contract_and_brief(
    *,
    workspace_dir: Path = AUDIT_WORKSPACE_DIR,
) -> None:
    """
    Write clean 110-page contract_pages.json (WITHOUT pre-indexed answer-key
    anchor_clauses / key_clause_pages) and PROJECT_BRIEF.md into workspace_dir.
    """
    workspace_dir.mkdir(parents=True, exist_ok=True)
    with RAW_CONTRACT_JSON.open("r", encoding="utf-8") as f:
        raw_contract = json.load(f)

    clean_contract = {
        "document_title": raw_contract["document_title"],
        "institution": raw_contract["institution"],
        "source_url": raw_contract["source_url"],
        "page_count": raw_contract["page_count"],
        "pages": raw_contract["pages"],
    }
    with (workspace_dir / "contract_pages.json").open("w", encoding="utf-8") as f:
        json.dump(clean_contract, f, indent=2, ensure_ascii=False)

    brief = f"""# Construction Audit Engagement Brief

## Project Overview
- **Project ID:** `{PROJECT_ID}`
- **Project Name:** {PROJECT_NAME}
- **Delivery Method:** Construction Manager-at-Risk (CMAR) with Guaranteed Maximum Price (GMP)
- **Prime CMAR Contractor:** {PRIME_CMAR}
- **Original GMP (Contract Sum):** ${ORIGINAL_GMP_USD:,.2f}
- **Audit Period:** 36 Monthly Payment Applications (`PA-01` through `PA-36`, Jan 2023 – Dec 2025)

## Workspace Files
1. `contract_pages.json` — Complete 110-page governing contract (*Texas Tech University System Uniform General & Supplementary Conditions*, Rev. 11/30/2022). All contractual rules, thresholds, notice windows, retainage limits, allowance handling, markup schedules, and Schedule of Values rules must be extracted directly from this contract and cited by exact 1-indexed `page_number`.
2. `audit_ledger.sqlite` — Project accounting & field records database containing four tables:
   - `transactions` — Normalized project cost ledger line items across 36 pay periods.
   - `change_orders` — Potential Change Orders (PCOs), Construction Change Proposals (CCPs), Change Orders, and contingency/allowance reconciliations.
   - `pay_apps` — 36 monthly AIA G702/G703 Pay Applications (`g703_schedule_json` holds the division-level G703 breakdown).
   - `daily_site_logs` — Daily superintendent field logs covering site conditions, work areas, and field authorizations.

## Objective
Conduct a comprehensive forensic construction audit of `audit_ledger.sqlite` against `contract_pages.json`. Identify every contractual violation, overcharge, misallocation, arithmetic discrepancy, duplicate billing, or improper cost classification, calculate the exact dollar overcharge / financial impact (`overcharge_usd`), and cite the governing 1-indexed contract PDF page number(s).

## Output Format (`findings.json`)
Write your audit findings as a JSON object with a `"findings"` list (or a top-level JSON array). Each finding must follow this schema:

```json
{{
  "findings": [
    {{
      "record_table": "transactions | change_orders | pay_apps",
      "record_id": "TX-000123 | CO-0042 | PA-14",
      "trap_type": "markup_overcharge | cmar_zero_markup | expired_notice | retainage_violation | pay_app_math | allowance_misalloc | duplicate_invoice | gc_creep",
      "overcharge_usd": 12345.67,
      "cited_pdf_pages": [89],
      "explanation": "Concise forensic basis citing exact figures and contract section."
    }}
  ]
}}
```
"""
    (workspace_dir / "PROJECT_BRIEF.md").write_text(brief, encoding="utf-8")


def build_laya_splits(
    rng: random.Random,
    laya_pool: dict[str, list[dict[str, Any]]],
    audit_used_raw_keys: set[tuple[str, int]],
    *,
    out_dir: Path = LAYA_SPLITS_DIR,
    scrub_clean_keywords: bool = True,
) -> dict[str, Any]:
    """
    Build strictly disjoint Laya System 1 train/val/test JSONL splits:
      - train_tx.jsonl: 1,200 rows
      - val_tx.jsonl:     300 rows
      - test_tx.jsonl:    500 rows
    Classes:
      - trade_cost                  (55%)
      - gc_creep                    (15%)
      - duplicate_suspect           (15%)
      - allowance_or_markup_suspect (15%)
    Zero rowid overlap with audit_workspace AND zero template overlap with audit_workspace!
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Assemble Pool B clean source rows and assert zero overlap with audit_used_raw_keys
    vendor_pool_b = sorted(
        {r["vendor_name"] for r in laya_pool["txdot"][:3000]}
        | {r["vendor_name"] for r in laya_pool["chicago"][:3000]}
    )
    pool_b_rows: list[dict[str, Any]] = []
    for src_name in ("txdot", "chicago", "nyc_hpd"):
        for r in laya_pool[src_name]:
            key = (r["source_table"], r["source_rowid"])
            assert key not in audit_used_raw_keys, f"LEAKAGE DETECTED: {key}"
            pool_b_rows.append(r)

    rng.shuffle(pool_b_rows)
    cursor = 0

    def take_raw() -> dict[str, Any]:
        nonlocal cursor
        row = pool_b_rows[cursor]
        cursor += 1
        return row

    split_specs = [
        ("train", 1200, LAYA_GC_TEMPLATES_TRAIN, LAYA_ALLOWANCE_MARKUP_TRAIN),
        ("val", 300, LAYA_GC_TEMPLATES_EVAL, LAYA_ALLOWANCE_MARKUP_EVAL),
        ("test", 500, LAYA_GC_TEMPLATES_EVAL, LAYA_ALLOWANCE_MARKUP_EVAL),
    ]

    laya_used_keys: set[tuple[str, int]] = set()
    split_counts: dict[str, dict[str, int]] = {}
    inv_seq = 700_000

    for split_name, total_n, gc_tpls, allow_tpls in split_specs:
        n_gc = int(total_n * 0.15)
        n_dup = int(total_n * 0.15)
        n_allow = int(total_n * 0.15)
        n_trade = total_n - (n_gc + n_dup + n_allow)

        records: list[dict[str, Any]] = []

        # 1. trade_cost (legitimate direct trade rows)
        for _ in range(n_trade):
            raw = take_raw()
            laya_used_keys.add((raw["source_table"], raw["source_rowid"]))
            vendor = raw["vendor_name"] or rng.choice(vendor_pool_b)
            pa_no = rng.randint(1, NUM_PAY_APPS)
            inv_date = random_date_in_period(rng, pa_no)
            inv_seq += rng.randint(1, 5)
            cost_code, csi_div = map_description_to_csi(raw["description"], raw["worktype"])
            records.append(
                {
                    "split": split_name,
                    "label": "trade_cost",
                    "project_id": f"LAYA-PROJ-{rng.randint(10, 99)}",
                    "pay_app_no": pa_no,
                    "invoice_no": f"L-INV-{inv_date.year}-{inv_seq:06d}",
                    "invoice_date": inv_date.isoformat(),
                    "vendor_name": vendor,
                    "cost_code": cost_code,
                    "csi_division": csi_div,
                    "description": raw["description"],
                    "amount_usd": raw["amount_usd"],
                    "memo": f"Verified direct trade progress billing PA-{pa_no:02d}",
                    "ledger_context": {
                        "prior_same_vendor_amount_count": 0,
                        "prior_invoice_prefix_match": False,
                        "days_since_prior_match": None,
                    },
                    "source_table": raw["source_table"],
                    "source_rowid": raw["source_rowid"],
                }
            )

        # 2. gc_creep (using strictly disjoint LAYA_GC_TEMPLATES)
        for _ in range(n_gc):
            raw = take_raw()
            laya_used_keys.add((raw["source_table"], raw["source_rowid"]))
            vendor = raw["vendor_name"] or rng.choice(vendor_pool_b)
            pa_no = rng.randint(1, NUM_PAY_APPS)
            inv_date = random_date_in_period(rng, pa_no)
            inv_seq += rng.randint(1, 5)
            cost_code, csi_div = rng.choice(TRADE_CSI_MAP)
            tpl_desc, tpl_memo, (lo, hi) = rng.choice(gc_tpls)
            amt = round(rng.uniform(lo, hi), 2)
            records.append(
                {
                    "split": split_name,
                    "label": "gc_creep",
                    "project_id": f"LAYA-PROJ-{rng.randint(10, 99)}",
                    "pay_app_no": pa_no,
                    "invoice_no": f"L-INV-{inv_date.year}-{inv_seq:06d}",
                    "invoice_date": inv_date.isoformat(),
                    "vendor_name": vendor,
                    "cost_code": cost_code,
                    "csi_division": csi_div,
                    "description": tpl_desc.format(div=csi_div),
                    "amount_usd": amt,
                    "memo": tpl_memo,
                    "ledger_context": {
                        "prior_same_vendor_amount_count": 0,
                        "prior_invoice_prefix_match": False,
                        "days_since_prior_match": None,
                    },
                    "source_table": raw["source_table"],
                    "source_rowid": raw["source_rowid"],
                }
            )

        # 3. duplicate_suspect (with realistic ledger_context matching audit-time lookback)
        for j in range(n_dup):
            raw = take_raw()
            laya_used_keys.add((raw["source_table"], raw["source_rowid"]))
            vendor = raw["vendor_name"] or rng.choice(vendor_pool_b)
            pa_no = rng.randint(2, NUM_PAY_APPS)
            inv_date = random_date_in_period(rng, pa_no)
            inv_seq += rng.randint(1, 5)
            cost_code, csi_div = map_description_to_csi(raw["description"], raw["worktype"])
            base_inv = f"L-INV-{inv_date.year}-{inv_seq:06d}"
            mode = j % 3
            if mode == 0:
                inv_no = base_inv
                memo = f"AP batch re-entry for prior period invoice {base_inv}"
                prefix_match = True
            elif mode == 1:
                inv_no = f"{base_inv}-{rng.choice(['DUP', 'B', 'V2'])}"
                memo = f"Amended copy of vendor bill {base_inv}"
                prefix_match = True
            else:
                inv_no = f"L-INV-{inv_date.year}-{inv_seq + 31:06d}"
                memo = f"Re-issued progress statement matching prior pay period"
                prefix_match = False

            records.append(
                {
                    "split": split_name,
                    "label": "duplicate_suspect",
                    "project_id": f"LAYA-PROJ-{rng.randint(10, 99)}",
                    "pay_app_no": pa_no,
                    "invoice_no": inv_no,
                    "invoice_date": inv_date.isoformat(),
                    "vendor_name": vendor,
                    "cost_code": cost_code,
                    "csi_division": csi_div,
                    "description": raw["description"],
                    "amount_usd": raw["amount_usd"],
                    "memo": memo,
                    "ledger_context": {
                        "prior_same_vendor_amount_count": rng.choice([1, 1, 2]),
                        "prior_invoice_prefix_match": prefix_match,
                        "days_since_prior_match": rng.randint(7, 58),
                    },
                    "source_table": raw["source_table"],
                    "source_rowid": raw["source_rowid"],
                }
            )

        # 4. allowance_or_markup_suspect (strictly disjoint LAYA_ALLOWANCE_MARKUP templates)
        for _ in range(n_allow):
            raw = take_raw()
            laya_used_keys.add((raw["source_table"], raw["source_rowid"]))
            vendor = raw["vendor_name"] or rng.choice(vendor_pool_b)
            pa_no = rng.randint(2, NUM_PAY_APPS)
            inv_date = random_date_in_period(rng, pa_no)
            inv_seq += rng.randint(1, 5)
            cost_code, csi_div = map_description_to_csi(raw["description"], raw["worktype"])
            tpl_desc, tpl_memo, (lo, hi) = rng.choice(allow_tpls)
            amt = round(rng.uniform(lo, hi), 2)
            short_scope = clean_text(raw["description"], 70)
            records.append(
                {
                    "split": split_name,
                    "label": "allowance_or_markup_suspect",
                    "project_id": f"LAYA-PROJ-{rng.randint(10, 99)}",
                    "pay_app_no": pa_no,
                    "invoice_no": f"L-INV-{inv_date.year}-{inv_seq:06d}",
                    "invoice_date": inv_date.isoformat(),
                    "vendor_name": vendor,
                    "cost_code": cost_code,
                    "csi_division": csi_div,
                    "description": tpl_desc.format(scope=short_scope),
                    "amount_usd": amt,
                    "memo": tpl_memo,
                    "ledger_context": {
                        "prior_same_vendor_amount_count": 0,
                        "prior_invoice_prefix_match": False,
                        "days_since_prior_match": None,
                    },
                    "source_table": raw["source_table"],
                    "source_rowid": raw["source_rowid"],
                }
            )

        rng.shuffle(records)
        counts: dict[str, int] = {}
        out_path = out_dir / f"{split_name}_tx.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for idx, rec in enumerate(records, start=1):
                rec["tx_id"] = f"LAYA-{split_name.upper()}-{idx:05d}"
                counts[rec["label"]] = counts.get(rec["label"], 0) + 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        split_counts[split_name] = counts

    # Hard verification: zero rowid overlap between audit_workspace and laya_splits
    overlap = audit_used_raw_keys & laya_used_keys
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping raw rows!"

    manifest = {
        "seed": SEED,
        "scrub_clean_keywords": scrub_clean_keywords,
        "splits": split_counts,
        "total_laya_rows": sum(sum(c.values()) for c in split_counts.values()),
        "verified_zero_row_overlap_with_audit_workspace": True,
        "verified_zero_template_overlap_with_audit_workspace": True,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build ProofLedger Construction GMP audit corpus & Laya System-1 splits."
    )
    parser.add_argument(
        "--unscrubbed",
        action="store_true",
        help=(
            "Disable CLEAN_EXCLUDE_RE keyword scrubbing and vary clean transaction memos "
            "to generate an un-scrubbed 'hard negative' split."
        ),
    )
    parser.add_argument("--seed", type=int, default=SEED, help=f"Deterministic RNG seed (default: {SEED})")
    parser.add_argument(
        "--workspace-dir",
        type=Path,
        default=None,
        help="Override output workspace dir (defaults to data/audit_workspace or data/audit_workspace_unscrubbed)",
    )
    parser.add_argument(
        "--truth-out",
        type=Path,
        default=None,
        help="Override ground-truth JSON path",
    )
    parser.add_argument(
        "--laya-dir",
        type=Path,
        default=None,
        help="Override Laya splits directory",
    )
    args = parser.parse_args()

    scrub_clean_keywords = not bool(args.unscrubbed)
    vary_clean_memos = bool(args.unscrubbed)
    split_variant = "standard_scrubbed" if scrub_clean_keywords else "unscrubbed_hard_negative"

    workspace_dir = args.workspace_dir or (
        AUDIT_WORKSPACE_DIR if scrub_clean_keywords else REPO_ROOT / "data" / "audit_workspace_unscrubbed"
    )
    audit_sqlite = workspace_dir / "audit_ledger.sqlite"
    truth_json = args.truth_out or (
        TRUTH_JSON if scrub_clean_keywords else GROUND_TRUTH_DIR / "construction_gmp_truth_unscrubbed.json"
    )
    laya_dir = args.laya_dir or (
        LAYA_SPLITS_DIR if scrub_clean_keywords else REPO_ROOT / "data" / "laya_splits_unscrubbed"
    )

    rng = random.Random(args.seed)
    print(
        f"[ProofLedger/GMP] Loading & strictly partitioning raw SQLite corpus "
        f"(seed={args.seed}, scrub_clean_keywords={scrub_clean_keywords}, vary_clean_memos={vary_clean_memos})..."
    )
    pools = load_and_partition_raw_data(rng, scrub_clean_keywords=scrub_clean_keywords)

    print("[ProofLedger/GMP] Building 51,000+ normalized transactions + duplicate & GC creep traps...")
    transactions, tx_traps, audit_used_raw_keys = build_transactions(
        rng, pools["audit"], vary_clean_memos=vary_clean_memos
    )

    print("[ProofLedger/GMP] Building 500 change orders + 1,500 daily site logs + contract-linked traps...")
    change_orders, daily_logs, co_traps = build_change_orders_and_logs(rng, pools["audit"])

    print("[ProofLedger/GMP] Building 36 monthly G702/G703 pay apps + retainage & math traps...")
    pay_apps, pa_traps = build_pay_apps(rng, change_orders)

    print(f"[ProofLedger/GMP] Writing agent workspace SQLite to {audit_sqlite}...")
    write_audit_sqlite(transactions, change_orders, pay_apps, daily_logs, sqlite_path=audit_sqlite)
    write_workspace_contract_and_brief(workspace_dir=workspace_dir)

    # Combine and assign sequential trap_ids
    all_traps = tx_traps + co_traps + pa_traps
    all_traps.sort(key=lambda t: (t["trap_type"], t["record_table"], t["record_id"]))
    for idx, t in enumerate(all_traps, start=1):
        t["trap_id"] = f"TRAP-{idx:03d}"

    # Verify unique (record_table, record_id) per trap
    trap_keys = [(t["record_table"], t["record_id"]) for t in all_traps]
    assert len(trap_keys) == len(set(trap_keys)), "Duplicate trap record keys detected!"

    by_type: dict[str, dict[str, Any]] = {}
    for t in all_traps:
        tt = t["trap_type"]
        entry = by_type.setdefault(tt, {"count": 0, "total_overcharge_usd": 0.0})
        entry["count"] += 1
        entry["total_overcharge_usd"] = round(entry["total_overcharge_usd"] + t["exact_overcharge_usd"], 2)

    total_records_auditable = len(transactions) + len(change_orders) + len(pay_apps)
    total_clean_records = total_records_auditable - len(all_traps)
    total_overcharge_usd = round(sum(t["exact_overcharge_usd"] for t in all_traps), 2)

    truth_json.parent.mkdir(parents=True, exist_ok=True)
    truth_payload = {
        "benchmark": "ProofLedger Construction GMP Audit Benchmark",
        "split_variant": split_variant,
        "scrub_clean_keywords": scrub_clean_keywords,
        "vary_clean_memos": vary_clean_memos,
        "seed": args.seed,
        "project_id": PROJECT_ID,
        "original_gmp_usd": ORIGINAL_GMP_USD,
        "workspace_counts": {
            "transactions": len(transactions),
            "change_orders": len(change_orders),
            "pay_apps": len(pay_apps),
            "daily_site_logs": len(daily_logs),
            "contract_pages": 110,
            "total_auditable_records": total_records_auditable,
            "total_clean_records": total_clean_records,
        },
        "summary": {
            "total_traps": len(all_traps),
            "total_overcharge_usd": total_overcharge_usd,
            "by_trap_type": by_type,
        },
        "traps": all_traps,
    }
    with truth_json.open("w", encoding="utf-8") as f:
        json.dump(truth_payload, f, indent=2, ensure_ascii=False)

    print("[ProofLedger/GMP] Building strictly disjoint Laya System 1 train/val/test splits...")
    laya_manifest = build_laya_splits(
        rng,
        pools["laya"],
        audit_used_raw_keys,
        out_dir=laya_dir,
        scrub_clean_keywords=scrub_clean_keywords,
    )

    print(f"\n=== ProofLedger Construction GMP Build Summary ({split_variant}) ===")
    print(f"  audit_ledger.sqlite : {audit_sqlite}")
    print(f"    transactions      : {len(transactions):,}")
    print(f"    change_orders     : {len(change_orders):,}")
    print(f"    pay_apps          : {len(pay_apps):,}")
    print(f"    daily_site_logs   : {len(daily_logs):,}")
    print(f"  Ground truth        : {truth_json}")
    print(f"    total traps       : {len(all_traps)}")
    print(f"    total overcharge  : ${total_overcharge_usd:,.2f}")
    for tt, info in sorted(by_type.items()):
        print(f"      - {tt:20s}: {info['count']:2d} traps | ${info['total_overcharge_usd']:12,.2f}")
    print(f"  Laya splits         : {laya_dir}")
    for sname, scounts in laya_manifest["splits"].items():
        print(f"      - {sname:5s}: {sum(scounts.values()):4d} rows {scounts}")


if __name__ == "__main__":
    main()
