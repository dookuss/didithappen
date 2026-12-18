# Handoff — DidItHappen (Universal Forensic Audit Engine & Local System-1 Harness)

**Repo:** `<repo-root>` (`master`)  
**Product Name:** **DidItHappen** *(rebranded from "BigACR" to avoid collision with commercial platform `bigacr.com`; backward-compatible package `local-system1-harness`, paths `benchmarks/bigacr/`, and CLI/MCP names retained)*  
**Test Suite:** `109` tests (`100` in `tests/`: `93` OK, `7` live-Laya auto-skipped while `laya-systemone.service` is stopped + `9/9` in `benchmarks/general/test_general_suites.py`)  
**External Dependencies:** Zero third-party Python dependencies in `src/harness/` (stdlib + system tools `bwrap`, `pdftotext`, `pdfinfo`, `pdftoppm`, `tesseract`).

---

## 1. What We Built (Core Moat vs. Secondary Module)

### Core Product: DidItHappen Forensic Audit Pipeline (CLI, Offline Web UI & 9-Tool MCP)
1. **Messy-Folder Ingestion (`ingest.py`):** Drop any chaotic folder of `.pdf` (text or rasterized scans with auto-OCR), multi-tab merged-header `.xlsx`, UTF-8 BOM ragged `.csv`, `.docx`, or `.json` → `ingest_folder(..., mirror_docs_to_ledger=True)` outputs normalized SQLite tables (`ingested_ledger.sqlite`, preserving alphanumeric IDs, `_entity_clusters` vendor deduplication, accounting negatives/dates, and mirrored `_document_pages`/`_document_sections`) + a multi-document 1-indexed FTS5 page store (`documents.sqlite`).
2. **Autonomous Rulebook Creator (`rulebook_creator.py`):** Exhaustively screens 100% of contract pages, runs a 2-pass adversarial atomic clause extractor with verbatim quote verification, profiles the SQLite ledger schema, compiles self-tested executable rules + explicit `unmapped_clauses` (100% partition guarantee — zero silently dropped clauses), and emits a 60-second Human Gate approval checklist (`didithappen create-rulebook` & MCP `create_rulebook`).
3. **Declarative Rulebook Engine (`rulebook.py`):** Human-approvable, schema-validated (`schema_version: "1.0"`, `validate_rulebook`) JSON/YAML rulebooks combining deterministic SQL (`sql_assertion`, `duplicate_detector`, `cross_table_deadline`) with calibrated System-1 semantic scoring (`s1_semantic_filter` via `gemini-decision-2`, offline `laya-system1-harness-421m`, or `heuristic`) in 3 triage buckets (`HIGH_CONFIDENCE`, `NEEDS_REVIEW`, `CLEAN`) and hardened verbatim PDF citation verification (`min_quote_chars=12`, word/numeric boundaries, distinct `page_only` status).
4. **Offline Clickable Proof Packet (`proof_packet.py`) & Local Web UI (`web_ui.py`):** Self-contained, zero-CDN, CSP-hardened `proof_packet.html` (exact math formula, verified verbatim PDF page quote, raw source row, local Stage/Dismiss review state, formula-safe CSV export, red error banner on failed rules) + `audit_export.csv` + SHA-256 `audit_report.json`, plus a zero-dependency `127.0.0.1` local web UI (`didithappen ui`) with CSRF protection and drag-and-drop workflow.
5. **Open System-1 Checkpoint (`hf_export/laya-system1-harness-421m/`, Apache-2.0):** 13.1-minute RTX 2060 LoRA fine-tune (811 MiB peak VRAM) on `convaiinnovations/laya` for offline `$0` adversarial bash safety + construction overhead creep triage.

### Secondary / Optional Module: Autonomous 1-Tool Bash Agent (`HarnessAgent`)
- `agent.py`, `sandbox.py`, `tree_memory.py`, `checkpoints.py`, and `llm_client.py` provide an optional `mini-swe-agent`-style 1-tool `bwrap` coding/analysis agent with pre-exec System-1 safety firewall, budget-gated `O(log N)` lossless Tree Memory, symlink-safe workspace checkpointing, and SQLite receipt logging (`receipts.db`). Kept secondary in positioning so it does not dilute DidItHappen's forensic audit core.

---

## 2. Security & Integrity Hardening (Wave 1 + Wave 2)

| Area | Hardening Landed |
|---|---|
| **Sandbox & Checkpoints** | Fail-closed `bwrap` (`--unshare-all`, `--new-session`, `</dev/null`; `--no-bwrap` requires `--i-understand-unsandboxed`); external `state_dir` outside workspace; symlink-safe atomic checkpoint restore (`O_NOFOLLOW` + path containment + `os.replace`); branch-safe `TreeMemory` rollups. |
| **Ingest Defense** | `O_NOFOLLOW` + `stat.S_ISREG` + root containment (blocks symlink/FIFO/device exfil); XLSX `XFD`/row/col caps (`MAX_SQLITE_COLS=900`); zip-bomb ratio/byte streaming caps; PDF page (`2000`) & OCR (`200`) caps + single-pass `pdftotext` + minimal clean subprocess env; per-file error recovery; alphanumeric ID preservation; `(-$100)` double-negation fix; automatic `mirror_docs_to_ledger=True`. |
| **Rulebook & SQL Safety** | `Path.as_uri() + "?mode=ro"`, `PRAGMA query_only=ON`, custom read-only SQLite authorizer (single-table restriction on `where_sql`), `SQLITE_LIMIT_LENGTH`, per-rule `set_progress_handler` deadline, bounded `fetchmany`, structured `filters`, S1 `max_items`/`max_cost_usd`/`dry_run`/cache, `validate_rulebook` (`schema_version: "1.0"`), hardened A2 citation verifier (`min_quote_chars=12`, word boundaries, `page_only` not counted as verified), strict CLI exit on `failed_rules_count > 0`. |
| **Proof Packet & MCP** | CSV formula neutralization in Python + JS; `\u003c`/`\u003e`/`\u0026` JSON script escaping; SHA-256 hash-pinned CSP meta tag; atomic writes; red `N RULE(S) ERRORED` banner; MCP `HARNESS_MCP_ROOTS` confinement; server-env-only credentials/URLs (no agent-controlled `s1_url`/`env_file`/`fail_open`); HTTPS host pinning for `GEMINI_API_KEY`; 8th MCP tool `validate_rulebook`. |
| **Benchmark & Grader Integrity** | Deleted ~680 LOC duplicate in `run_bigacr_arm4_hybrid.py` (thin CLI wrapper over `harness.bigacr_engine.run_construction_gmp_audit`) and ~840 LOC duplicate rulebooks/`_mirror_documents_to_ledger` in `run_multidomain_proof.py`; closed all 3 loopholes in `grade_audit.py` (non-empty `trap_type`, 3-tuple dedup, bounded citation precision); added `--unscrubbed` hard-negative split flag in `build_audit_dataset.py`; de-overfitted all rulebooks + created live `construction_gmp_rulebook.json`; fixed nested `metrics` key bug, `pay_apps` `raw_record` lookup, and `114,463` unique-record counting; untracked `.gitignore`d `results/run_state` from git index. |

---

## 3. Live Machine & Integration State

| Component | Status | Notes |
|---|---|---|
| **Antigravity MCP (`local-system1-harness`)** | **LIVE** in `~/.gemini/config/mcp_config.json` | 8 tools (`validate_rulebook` added alongside the 7 existing tools) wired to `gemini_decision_2` (`0` local VRAM); loads `GEMINI_API_KEY` via server-only `HARNESS_ENV_FILE` (zero secrets in `mcp_config.json` or tool args). |
| **`laya-systemone.service` (`:8797`)** | **Stopped (`inactive`)** | Intentionally stopped to free `3.7 GB` VRAM on RTX 2060 (`4.6 GB` free). Re-enable anytime with `systemctl --user start laya-systemone.service`. |
| **Local Ollama (`:11434`)** | Installed (`~/.local/bin/ollama`, zero-sudo) | Models pulled: `qwen3-coder:30b`, `qwen2.5-coder:7b`, `qwen2.5-coder:3b`. |
| **Open Weights (HF Export)** | Ready locally (not uploaded) | `hf_export/laya-system1-harness-421m/` (Apache-2.0, merged 804 MB FP16 `model.safetensors` + 21.3 MB LoRA adapter + model card + `LICENSE`). |

---

## 4. Code & Artifact Map

### Core Engine (`src/harness/`)
- `_util.py` — Shared hardened utilities (`open_readonly_sqlite`, `set_readonly_authorizer`, `set_query_deadline`, `http_json`, `validate_url`, `escape_csv_formula`, `atomic_write_text`, `validate_allowed_root`, `load_env_file_if_unset`, `sanitize_fts_query`).
- `ingest.py` — Universal messy-folder ingester (`.pdf` + `tesseract` OCR fallback, stdlib `.xlsx`/`.docx`, BOM/ragged `.csv`, `_entity_clusters`, `_document_pages`/`_document_sections` ledger mirroring, multi-doc FTS5 `documents.sqlite`).
- `rulebook.py` — Declarative `schema_version: "1.0"` JSON/YAML rule engine (`sql_assertion`, `duplicate_detector`, `s1_semantic_filter`, `cross_table_deadline`, `validate_rulebook`, hardened verbatim PDF citation verifier, SHA-256 receipts).
- `proof_packet.py` — Offline zero-CDN CSP-hardened clickable `proof_packet.html` + formula-safe `audit_export.csv` + `audit_report.json`.
- `system1.py` — Pluggable System-1 backends: `GeminiDecision2Backend` (HTTPS host-pinned to `generativelanguage.googleapis.com`), offline `LayaBackend` (`:8797`), `HeuristicBackend`.
- `rulebook_creator.py` — Multi-model autonomous rulebook compiler (100% page screening, 2-pass adversarial clause extraction, SQLite schema profiling, auto-repair validation loop, 100% clause partition guarantee + Human Gate checklist).
- `web_ui.py` — Zero-dependency `127.0.0.1` offline local web UI (`didithappen ui`) with CSRF/Origin protection, drag-and-drop upload, Human Gate rule approval, and embedded live `proof_packet.html`.
- `cli.py` & `mcp_server.py` — Standalone `didithappen` CLI (`ingest`, `create-rulebook`, `validate-rulebook`, `audit-rulebook`, `ui`, `audit-bigacr`, `classify`, `contract-search`, `contract-page`, `health`, `run`) and 9-tool zero-dep stdio MCP server (`didithappen-mcp`).
- `bigacr_engine.py` — Canonical Construction GMP audit runner (`run_construction_gmp_audit`, alias `run_bigacr_audit`).
- `agent.py`, `sandbox.py`, `tree_memory.py`, `checkpoints.py`, `llm_client.py`, `s1_cli.py`, `memory_cli.py` — Optional 1-tool `bwrap` coding agent module.

### Clickable Demo Proof Packets (`results/proof_packets/`)
- **Domain 1 — CRE Lease / CAM:** `results/proof_packets/cre_lease_cam/proof_packet.html`
- **Domain 2 — Municipal Vendor Procurement:** `results/proof_packets/vendor_procurement/proof_packet.html`
- **Domain 3 — Multi-Format Nightmare Folder:** `results/proof_packets/nightmare_folder/proof_packet.html`
- **Domain 4 — Construction GMP (Texas Tech UGSC):** `results/proof_packets/bigacr_texas_tech/proof_packet.html`

### Benchmarks, Rulebooks & Training
- `SCORECARD.md` — Master unfiltered benchmark scorecard across all runs.
- `benchmarks/multidomain/rulebooks/` — 4 canonical schema-validated rulebooks (`cre_cam_rulebook.json`, `scag_procurement_rulebook.json`, `csu_nightmare_rulebook.json`, `construction_gmp_rulebook.json`).
- `benchmarks/multidomain/run_multidomain_proof.py` — End-to-end 4-domain live proof suite (`--backend gemini_decision_2|heuristic|laya`).
- `benchmarks/bigacr/` — Domain 4 Construction GMP corpus downloader, dataset generator (`build_audit_dataset.py` with `--unscrubbed`), hardened grader (`grade_audit.py`), thin hybrid CLI wrapper (`run_bigacr_arm4_hybrid.py`), and 4-arm ablation runner.
- `benchmarks/general/` — Optional coding/terminal/context-rot/safety/loop-breaker suites.
- `training/finetune_laya_system1.py` — Reproducible RTX 2060 LoRA fine-tune script.

---

## 5. Verified Results Summary (Audited & Uninflated)

1. **4-Domain Live DidItHappen Suite (`gemini-decision-2`, `0` VRAM, Zero Cached Replay, Zero Rule Errors):**
   - **`114,463` unique records** (`247,623` rule evaluations) & **`346` PDF pages** across 4 domains.
   - **Domains 1–3 (`CRE Lease / CAM`, `Vendor Procurement`, `Nightmare Folder`):** **`47 / 47` (`1.0000` HC F1, `0` HC FPs)**, **`100.00%` (`$3,854,642.61`)** recovery, `1` genuinely vague real L.A. row (`LA-01795`) routed to `NEEDS_REVIEW`, **`100.0%` (`48/48`)** verified verbatim citations, `$0.00233` API cost. *(Domain 2 note: the 3 `chicago_vendor_payments` rules evaluate the 51 synthetic procurement rows because all 40,149 real Chicago rows carry `COMPETITIVE_BID`; `SCAG_DUP_VENDOR_PAYMENTS` evaluates 500 real Chicago vouchers + 10 synthetic rows.)*
   - **Domain 4 (`Construction GMP` — live `construction_gmp_rulebook.json`):** **`74 / 74` (`100.0%` Recall)**, **`100.00%` (`$3,545,296.42`)** recovery of all planted traps (`62/62` deterministic traps at `1.0000` P/R/F1 & `$0.00` error), plus `37` unlabeled real Chicago non-trade background rows (e.g. `MOBILE OFFICE AND TRAILER RENTAL`, `Project Coordination Office`, `Telephone Equipment`, `Fleet Washing`) flagged by un-cheated `gemini-decision-2` (`0.6667` P / `1.0000` R / `0.8000` F1 against the 74 planted labels), **`100.0%` (`124/124`)** verified verbatim citations, `5.67s`, `$0.00603`.
   - **Combined 4-Domain Totals:** **`121 / 121` Recall (`100.0%`)**, `0.8674` HC F1 (`37` unlabeled Domain 4 real background flags), **`100.00%` (`$7,399,939.03`)** planted recovery, **`100.0%` (`172/172`)** verified ≥19-char verbatim PDF citations, **`31.04s`** true total wall clock (including Domain 4 live), **`$0.00836`** total API cost, **`4/4` `node --check` PASS**.
2. **System-1 Head-to-Head (Held-Out Splits):**
   - **`gemini-decision-2` (Zero-Shot, `0` VRAM):** `100.0%` (`500/500`) GMP 4-class, `100.0%` (`32/32`, `0%` FP, `1.0000` AUC) Adversarial Bash Safety — `1,064` calls in `27.6s` for `$0.0198`. *(Caveat: `val_tx.jsonl`/`test_tx.jsonl` share synthetic templates; see `SCORECARD.md`.)*
   - **Fine-Tuned `laya-system1-harness-421m` (Offline, `$0`, Apache-2.0):** `98.0%` (`490/500`) GMP 4-class (`1.0000` `gc_creep` F1), `100.0%` (`32/32`, `3.1%` FP, `1.0000` AUC) Bash Safety — `101 rows/sec` on RTX 2060.
3. **Optional Coding Agent Module (`HarnessAgent` v4 vs. `mini-swe-agent v2.4.6`, `qwen3-coder:30b`, Blind Set E, Equal 14-Turn Cap):**
   - **`9 / 10` (`90.0%`)** full solves (`148/168` unit tests) vs. `mini-swe-agent`'s `10 / 10` (`100%`), using `11.4%` fewer prompt tokens (`191.2K` vs `215.7K`), `85.95%` real Ollama KV-cache reuse, `0` semantic safety FPs, and `$0.0016` Decision-2 cost (1.6× slower wall clock).

---

## 6. Verified Quickstart Commands

```bash
cd <repo-root>

# 1. Run full unit + general benchmark test suites (104 tests total)
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m unittest benchmarks/general/test_general_suites.py -v

# 2. Ingest ANY messy folder (.pdf/OCR, .xlsx, .csv, .docx) -> SQLite + FTS5 + mirrored doc tables
PYTHONPATH=src python3 -m harness.cli ingest data/multidomain_raw/nightmare_folder \
  --out /tmp/ingested --json

# 3. Validate declarative rulebook against schema & ingested SQLite ledger
PYTHONPATH=src python3 -m harness.cli validate-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/ingested/ingested_ledger.sqlite

# 4. Run strict rulebook audit -> clickable proof_packet.html + CSV + JSON
#    Offline heuristic mode (zero API keys):
PYTHONPATH=src python3 -m harness.cli audit-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/ingested/ingested_ledger.sqlite \
  --docs /tmp/ingested/documents.sqlite \
  --out-dir /tmp/proof_out \
  --strict --backend heuristic

#    Live calibrated Gemini Decision 2 mode:
PYTHONPATH=src python3 -m harness.cli audit-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/ingested/ingested_ledger.sqlite \
  --docs /tmp/ingested/documents.sqlite \
  --out-dir /tmp/proof_out_d2 \
  --strict --backend gemini_decision_2 \
  --env-file ~/.config/didithappen/.env

# 5. Run the 4-domain end-to-end proof suite
PYTHONPATH=src python3 benchmarks/multidomain/run_multidomain_proof.py \
  --backend gemini_decision_2 --env-file ~/.config/didithappen/.env
```

---

## 7. Prior Art Credits

DidItHappen explicitly acknowledges prior art that inspired its architecture:
- `convaiinnovations/laya` (Apache-2.0 non-autoregressive 421M System-1 base model)
- Princeton `mini-swe-agent` (1-tool text bash loop + explicit submission protocol for the optional agent module)
- Cloudflare Code Mode (collapsed programmable execution surface)
- Voltropy LCM (`arXiv:2605.04050`) & CMV (`arXiv:2602.22402`) (lossless hierarchical context compaction)
- LOTUS (`arXiv:2407.11418`) & DocETL (`arXiv:2410.12185`) (declarative semantic operators & document ETL)
- Google LangExtract (verbatim source-grounded structured extraction)
- Great Expectations (declarative validation suites)
