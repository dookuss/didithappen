# DidItHappen — Zero-Dependency Forensic Document & Ledger Audit Engine

[![CI](https://github.com/dookuss/didithappen/actions/workflows/ci.yml/badge.svg)](https://github.com/dookuss/didithappen/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)

**DidItHappen** turns chaotic folders of contracts, policies, spreadsheets, bills, and scanned PDFs into deterministic, citation-verified, offline review packets — running **100% locally (`$0.00`)** via **ModernBERT v2 + O(log N) Blackboard + local Ollama** (with zero third-party Python dependencies required for the core SQLite engine). Every flagged violation pins straight to exact math/dates and the verbatim governing PDF page quote.

![DidItHappen Offline Proof Packet Preview](assets/proof_packet_preview.png)

```text
Messy Folder (.pdf / OCR scans / .xlsx / BOM .csv / .docx)
        │
        ▼  1. ingest_folder()  [stdlib + pdftotext/tesseract]
Normalized SQLite Ledger (_entity_clusters + _document_pages/_sections) + FTS5 Doc Store
        │
        ▼  2. create_rulebook_draft() / run_rulebook_audit()  [O(log N) Blackboard + JSON/YAML rulebooks]
Deterministic SQL Math + ModernBERT v2 (395M, Apache-2.0) + Local Ollama ($0.00) or Cloud Gemini
   + Dynamic Verbatim PDF Citation Verification (≥12-char word-bounded quotes, zero hallucinated pages)
        │
        ▼  3. render_proof_packet()  [zero-CDN, CSP-hardened HTML + formula-safe CSV + SHA-256 JSON]
Offline Clickable proof_packet.html + audit_export.csv + audit_report.json
```

## Core Artifacts & Differentiators

1. **Universal Zero-Dependency Forensic Audit Engine (`src/harness/`):**
   - **`ingest.py`**: Ingests chaotic folders of `.pdf` (text + `tesseract` OCR fallback), multi-tab merged-header `.xlsx`, UTF-8 BOM / ragged `.csv`, `.docx`, and `.json` into normalized SQLite tables, automatic `_entity_clusters` vendor deduplication, mirrored `_document_pages`/`_document_sections` tables, and a 1-indexed FTS5 document store.
   - **`rulebook.py`**: Executes schema-validated (`schema_version: "1.0"`) declarative JSON/YAML rulebooks (`sql_assertion`, `duplicate_detector`, `cross_table_deadline`, `s1_semantic_filter`) under strict read-only SQLite authorizer + CPU/memory bounds, calibrated 3-bucket triage (`HIGH_CONFIDENCE`, `NEEDS_REVIEW`, `CLEAN`), S1 spend/item caps & caching, and verbatim PDF citation verification.
   - **`proof_packet.py`**: Generates a self-contained, zero-CDN, CSP-hardened offline clickable **`proof_packet.html`** (exact math formula, verified verbatim PDF page quote, raw source row, local Stage/Dismiss review state, formula-safe CSV export) plus `audit_export.csv` and SHA-256 `audit_report.json`.
   - **`rulebook_creator.py`**: Multi-stage autonomous rulebook compiler — screens 100% of contract pages, runs a 2-pass adversarial atomic clause hunt, profiles the SQLite ledger, auto-repairs SQL/citations, guarantees **zero silently dropped clauses** (`compiled_rules ∪ unmapped_clauses == all_extracted_clauses`), and outputs a 60-second Human Gate approval checklist (`didithappen create-rulebook` & MCP `create_rulebook`).
   - **`web_ui.py`**: Zero-dependency, 100% offline local web UI (`didithappen ui` on `127.0.0.1` with CSRF protection & zero external CDNs) — drop contracts + messy files, approve rules at the Human Gate, and inspect/export the live `proof_packet.html`.
   - **`offline_audit.py`**: Ledger-First Boundary-Grounded `O(log N)` Blackboard compiler — runs `ModernBERT v2` table bouncer + full-table excluded-expense scan on local GPU, deterministic math/duplicate/cap invariants, and local Ollama (`qwen2.5-coder:7b`) boundary-grounded deadline & cap verification at `$0.00` API cost (`95.7%` recall, `99.0%` precision, `0.973` F1, `100.0%` verified citations across `27` unseen multi-industry contracts / `969` pages at `13.6s/doc`).
   - **`cli.py` & `mcp_server.py`**: Standalone `didithappen` CLI (`ui`, `ingest`, `create-rulebook`, `validate-rulebook`, `audit-rulebook`, `audit-gmp`, `classify`, `contract-search`, `contract-page`, `health`, `run`) and zero-dependency 9-tool stdio MCP server (`didithappen-mcp`).
2. **Open Local System-1 Models (`ModernBERT v2` 395M & `Laya` 421M, Apache-2.0):**
   - Local `ModernBERT v2` (395M, Apache-2.0, auto-discovered from `./models/modernbert_v2_multi` or `~/.didithappen/models/modernbert_v2_multi`) delivers `99.0%` audit recall on sealed CUAD clauses, `1.0000` AUC on Construction GMP / Table Bouncer / Bash Safety, and swaps seamlessly with `gemini-decision-2` or zero-VRAM `heuristic` via `src/harness/system1.py`.
3. **Optional / Secondary Module — Sandboxed 1-Tool Bash Agent (`HarnessAgent`):**
   - `src/harness/agent.py`, `sandbox.py`, `tree_memory.py`, and `checkpoints.py` provide an optional `mini-swe-agent`-style 1-tool `bwrap` coding/analysis agent with pre-exec System-1 safety gating, budget-gated `O(log N)` lossless Tree Memory, and symlink-safe workspace checkpointing.

---

## True Blind Unseen-Contract Proof (Zero Hand-Written Rules)

To test cold generalization without hand-authoring a single rule, we downloaded the official public **Emory University Outside Counsel Policy (May 22, 2025, 9 pages)** (`ogc.emory.edu`), generated a 1,000-row legal billing ledger containing 18 violations across 7 policy categories + realistic hard negatives (e.g., *drafting a reply brief while traveling*, explicitly permitted by Emory policy), and ran `didithappen create-rulebook` → `audit-rulebook` **completely blind with zero hints and zero human edits** ([`benchmarks/blind_unseen_legal/run_blind_emory_proof.py`](benchmarks/blind_unseen_legal/run_blind_emory_proof.py), [`results/blind_unseen_emory_proof.json`](results/blind_unseen_emory_proof.json)):

| Metric | Blind Unseen Result (0 Hints, 0 Manual Edits) |
|---|---|
| **Contract Coverage** | `9 / 9` pages screened (`100%`), `24` atomic clauses extracted (`8` compiled rules + `16` explicitly surfaced in `unmapped_clauses`, **`0` silently dropped**) |
| **Rule Validity & Verbatim Citations** | **`0` validation errors**, **`0` failed rules**, **`8 / 8` (`100.0%`)** verbatim PDF citations verified |
| **Blind Audit Accuracy (1,000 rows)** | **`14 / 18` traps caught across `6 / 7` categories**, **`0` false positives (`1.0000` Precision, `0.7778` Recall, `0.8750` F1)** across `982` clean + hard-negative rows |
| **Runtime & Live API Cost** | `57.0s` one-time rulebook compile (`$0.143`) · `30.6s` audit (`$0.017` S1 cost) |

*Why the 60-second Human Gate matters:* The 2 missed rule families (unapproved rate increase & Westlaw database fee) were already extracted in the 24 Atomic Clauses and explicitly surfaced in `unmapped_clauses`—showing humans exactly what isn't automated yet so nothing fails silently.

---

## Verified 4-Domain Live Proof Summary (`gemini-decision-2`, Zero Cached Replay)

All 4 domains run end-to-end from disk-loaded, schema-validated, domain-general rulebooks (`benchmarks/multidomain/rulebooks/*.json`) with live `gemini-decision-2` (`0` local VRAM), zero rule errors, and hardened verbatim PDF citation checks (`results/multidomain_4domain_proof.json`):

| Domain | Unique Records (`Rule Evals`) | Planted Traps Caught (`HC TP / FP / FN`) | Planted Dollar Recovery | Verbatim PDF Citations | Wall Clock | Live S1 Cost |
|---|---:|---:|---:|---:|---:|---:|
| **1. CRE Lease / CAM** (ZipRecruiter 159p + L.A. Facilities) | `20,579` (`20,615`) | **20 / 0 / 0** (`1.0000` HC F1, `1` NR*) | **100.00%** (`$963,390.11`) | **100.0%** (`21/21`) | `5.99s` | `$0.00147` |
| **2. Vendor Procurement** (SCAG 77p + Chicago Payments†) | `40,710` (`121,110`) | **20 / 0 / 0** (`1.0000` HC F1) | **100.00%** (`$2,818,840.00`) | **100.0%** (`20/20`) | `16.69s` | `$0.00040` |
| **3. Multi-Format Nightmare Folder** (5 formats + 300-DPI OCR) | `116` (`138`) | **7 / 0 / 0** (`1.0000` HC F1) | **100.00%** (`$72,412.50`) | **100.0%** (`7/7`) | `2.64s` | `$0.00046` |
| **4. Construction GMP** (Texas Tech 110p + 53K Ledger‡) | `53,058` (`105,760`) | **74 / 37‡ / 0** (`1.0000` Recall, `0.8000` F1) | **100.00%** (`$3,545,296.42`) | **100.0%** (`124/124`) | `5.67s` | `$0.00603` |
| **TOTAL (4 Domains Live)** | **`114,463`** (`247,623`) | **`121 / 37‡ / 0`** (`1.0000` R / `0.8674` F1) | **`100.00%`** (`$7,399,939.03`) | **`100.0%`** (`172/172`) | **`31.04s`** | **`$0.00836`** |

*\*Domain 1 routes 1 genuinely vague real L.A. row (`LA-01795`, `"MATERIALS"`) to `NEEDS_REVIEW` with `0` HC false positives. †Domain 2 provenance note: all `40,149` real Chicago rows carry `procurement_method='COMPETITIVE_BID'` and are filtered out of the 3 `MICRO_PURCHASE`/`SOLE_SOURCE`/`CONSULTING` rules (which evaluate the `51` synthetic procurement rows), while `SCAG_DUP_VENDOR_PAYMENTS` evaluates all `500` real Chicago vouchers in `vendor_ap_invoices` + `10` synthetic rows. ‡Domain 4 runs `construction_gmp_rulebook.json` live with zero memo-shortcut cheating: all `62/62` deterministic traps achieve `1.0000` P/R/F1 (`$0.00` error), and un-cheated `gemini-decision-2` catches `12/12` planted `gc_creep` traps plus `37` unlabeled real Chicago non-trade background rows (e.g. `MOBILE OFFICE AND TRAILER RENTAL`, `Project Coordination Office`, `Telephone Equipment`, `Fleet Washing`) that genuinely represent non-trade overhead.*

See [SCORECARD.md](SCORECARD.md) for full unfiltered benchmark tables, limitations, and Laya 421M ablations.

---

## Quickstart

```bash
git clone https://github.com/dookuss/didithappen.git
cd didithappen

# 1. Launch the 100% offline local web UI (Drop Contract -> Drop Everything Else -> Proof Packet)
PYTHONPATH=src python3 -m harness.cli ui

# 2. Run full test suites (100 core/security/ingest/rulebook/creator/UI/CLI/MCP + 9 general = 109 tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m unittest benchmarks/general/test_general_suites.py -v

# 2. Ingest a chaotic multi-format folder (.pdf/OCR, .xlsx, BOM .csv, .docx) -> SQLite + FTS5
PYTHONPATH=src python3 -m harness.cli ingest data/multidomain_raw/nightmare_folder \
  --out /tmp/pl_ingested --json

# 3. Validate a declarative rulebook against schema + ingested ledger tables/columns
PYTHONPATH=src python3 -m harness.cli validate-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/pl_ingested/ingested_ledger.sqlite

# 4. Run strict rulebook audit -> offline clickable proof_packet.html + CSV + JSON
#    (offline heuristic mode; swap --backend gemini_decision_2 --env-file ... for live calibrated S1)
PYTHONPATH=src python3 -m harness.cli audit-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/pl_ingested/ingested_ledger.sqlite \
  --docs /tmp/pl_ingested/documents.sqlite \
  --out-dir /tmp/pl_proof_out \
  --strict --backend heuristic

# 5. Optional: generate an un-scrubbed hard-negative Construction GMP split
python3 benchmarks/construction_gmp/build_audit_dataset.py --unscrubbed
```

---

## Security & Reliability Hardening

- **Read-Only Sandboxed SQL:** `Path.as_uri() + "?mode=ro"`, `PRAGMA query_only=ON`, custom `sqlite3` authorizer (single-table `allowed_tables` enforcement on `where_sql`), `SQLITE_LIMIT_LENGTH`, per-rule `set_progress_handler` deadline, and bounded `fetchmany(max_rows + 1)`.
- **Untrusted Document Defense:** `O_NOFOLLOW` + regular-file containment checks on ingest (rejecting symlinks, FIFOs, and external paths), XLSX `XFD`/row/column caps (`MAX_SQLITE_COLS=900`), zip-bomb ratio/byte limits, PDF page/OCR caps with clean subprocess env, per-file error recovery, and preserved alphanumeric IDs.
- **Proof Packet & Credential Safety:** CSV formula neutralization (`=`, `+`, `-`, `@`, `\t`, `\r`, fullwidth variants) in both Python and inline JS, `\u003c`/`\u003e`/`\u0026` script-safe JSON escaping, SHA-256 hash-pinned CSP meta tag, atomic file writes, prominent error banner on failed rules, HTTPS host pinning for `GEMINI_API_KEY`, and `HARNESS_MCP_ROOTS` path confinement in MCP.
- **Optional Agent Sandbox:** Fail-closed `bwrap` (`--unshare-all`, `--new-session`, `--i-understand-unsandboxed` required for host fallback), external `state_dir` outside workspace, and symlink-safe atomic checkpoint restore.

---

## Prior Art & Acknowledgments

DidItHappen synthesizes and builds directly on published ideas and open-source work from the broader ecosystem:

- **[`convaiinnovations/laya`](https://huggingface.co/convaiinnovations)** — Open Apache-2.0 non-autoregressive 421M System-1 base model used to fine-tune `laya-system1-harness-421m`.
- **Princeton [`mini-swe-agent`](https://github.com/SWE-agent/mini-swe-agent)** — Direct inspiration for the optional 1-tool text-bash agent loop, format reprompting, and explicit submission sentinel (`COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`).
- **Cloudflare [Code Mode](https://blog.cloudflare.com/code-mode-the-better-way-to-use-mcp/)** — Collapsing sprawling tool schemas into a programmable execution interface.
- **Voltropy LCM (`arXiv:2605.04050`) & CMV (`arXiv:2602.22402`)** — Prior art on lossless hierarchical context compaction and contextual memory virtualization that informs `tree_memory.py`.
- **LOTUS (`arXiv:2407.11418`) & DocETL (`arXiv:2410.12185`)** — Declarative semantic operators over structured tables and LLM-powered document ETL pipelines.
- **Google [LangExtract](https://github.com/google/langextract)** — Structured extraction grounded in verbatim source spans.
- **[Great Expectations](https://greatexpectations.io/)** — Declarative expectation suites and data-quality validation reports.

## License

**DidItHappen** is licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [LICENSE](LICENSE). Free to run locally, audit, and self-host; commercial licensing for closed-source or hosted SaaS embedding is available on request.

See [HANDOFF.md](HANDOFF.md) for operational state, MCP wiring, and architecture map.
