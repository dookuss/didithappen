# Handoff — Local System-1 Harness & Universal Audit Engine

**Repo:** `/home/dookus/.gemini/antigravity/scratch/local-system1-harness` (`master`)  
**Projects Hub ID:** `local-system1-harness` (*Local System-1 Harness & BigACR Bench*)  
**Test Suite:** `57` tests passing (`48` core/ingest/rulebook/proof/CLI/MCP + `9` general suites; `7` live-Laya tests auto-skip while `laya-systemone.service` is stopped)  
**External Dependencies:** Zero third-party Python dependencies in `src/harness/` (stdlib + system tools `bwrap`, `pdftotext`, `pdfinfo`, `pdftoppm`, `tesseract`).

---

## 1. What We Built (Plain English)

A standalone, zero-bloat **System-1 + Code-Mode + Lossless Memory** engine built for two workflows:

1. **Universal "Clean Up This Shit" Audit Pipeline (Direct CLI & Antigravity MCP):**
   - Drop any chaotic folder of **`.pdf` (text or rasterized scans with auto-OCR), multi-tab merged-header `.xlsx`, UTF-8 BOM ragged `.csv`, `.docx`, `.json`** → `ingest_folder()` turns it into clean normalized SQLite tables (`_entity_clusters` vendor alias deduplication, accounting negatives/date parsing) + a multi-document 1-indexed FTS5 page-quote store.
   - Run a **human-approvable declarative Rulebook** (`sql_assertion`, `duplicate_detector`, `cross_table_deadline`, and **`gemini-decision-2`** / offline **`Laya 421M`** semantic `noul`/`choice` checks with 3-bucket calibrated triage: `HIGH_CONFIDENCE`, `NEEDS_REVIEW`, `CLEAN`) and dynamically verify every PDF page citation against the real PDF text.
   - Output a self-contained, offline, clickable **`proof_packet.html`** (exact math formula + verified verbatim PDF page quote + raw source row + Stage/Dismiss + Export Reviewed CSV) + `audit_export.csv` + SHA-256 `audit_report.json`.
2. **Autonomous 1-Tool `bash` Agent Harness (`HarnessAgent`):**
   - Gives any OpenAI-compatible local/cloud LLM **1 jailed `bash` tool (`bwrap`)**, a **pre-exec System-1 safety firewall** (`gemini-decision-2` or offline fine-tuned `Laya 421M`), **budget-gated `O(log N)` lossless Tree Memory** (stays 100% verbatim append-only below 10K tokens, switches seamlessly to expandable tree/blobs above 10K), **automatic workspace checkpointing & anti-regression**, **pre-submit critic**, and **SQLite receipt logging (`receipts.db`)**.

---

## 2. Live Machine & Integration State

| Component | Status | Notes |
|---|---|---|
| **Antigravity MCP (`local-system1-harness`)** | **LIVE** in `/home/dookus/.gemini/config/mcp_config.json` | 7 tools wired to `gemini_decision_2` (`0` local VRAM); loads `GEMINI_API_KEY` quietly via `HARNESS_ENV_FILE=/home/dookus/.config/patriot-voice/voice.env` (zero secrets in `mcp_config.json`). |
| **`laya-systemone.service` (`:8797`)** | **Stopped (`inactive`)** | Intentionally stopped to free `3.7 GB` VRAM on RTX 2060 (`4.6 GB` free) so Quickshell never crashes and `qwen3-coder:30b` runs at `19.9 tok/s` (`95%` GPU). Re-enable anytime with `systemctl --user start laya-systemone.service`. |
| **Local Ollama (`:11434`)** | Installed (`~/.local/bin/ollama`, zero-sudo) | Models pulled: `qwen3-coder:30b` (30.5B MoE / 3.3B active, `19.9 tok/s`), `qwen2.5-coder:7b`, `qwen2.5-coder:3b`. |
| **Fine-Tuned Open Weights (HF Export)** | Ready locally (not uploaded) | `hf_export/laya-system1-harness-421m/` (Apache-2.0, merged 804 MB FP16 `model.safetensors` + 21.3 MB LoRA adapter + YAML model card + `LICENSE`). |

---

## 3. Code & Artifact Map

### Core Engine (`src/harness/`)
- `ingest.py` — Universal messy-folder ingester (`.pdf` + `tesseract` OCR fallback, stdlib `.xlsx`/`.docx`, BOM/ragged `.csv`, preamble header auto-detection, accounting negatives/dates, `_entity_clusters` vendor clustering, multi-doc FTS5 `documents.sqlite`).
- `rulebook.py` — Declarative JSON/YAML rule engine (`sql_assertion`, `duplicate_detector`, `s1_semantic_filter` 3-bucket triage, `cross_table_deadline`, dynamic PDF citation anti-hallucination verifier, SHA-256 receipts).
- `proof_packet.py` — Self-contained offline clickable `proof_packet.html` + `audit_export.csv` + `audit_report.json`.
- `system1.py` — Pluggable System 1 backends: official `GeminiDecision2Backend` (`/v1beta/decisions`, concurrent batching), local `LayaBackend` (`:8797`), `JevBackend`, `HeuristicBackend`.
- `agent.py`, `sandbox.py`, `tree_memory.py`, `checkpoints.py`, `llm_client.py` — v4 autonomous 1-tool `bash` harness, `bwrap` sandbox, lossless `tool_blobs` + budget-gated `O(log N)` Tree Memory, workspace checkpointer, and SQLite `ReceiptLedger`.
- `cli.py` & `mcp_server.py` — Standalone `local-harness` CLI and zero-dep 7-tool Antigravity stdio MCP server.
- `bigacr_engine.py`, `s1_cli.py`, `memory_cli.py` — Reusable BigACR audit runner and in-sandbox CLI helpers.

### Clickable Demo Proof Packets (`results/proof_packets/`)
- **CRE Lease / CAM (ZipRecruiter 159p SEC Lease + 20,041 real L.A. rows):** `results/proof_packets/cre_lease_cam/proof_packet.html`
- **Municipal Vendor Procurement (SCAG 77p Manual + 40,149 real Chicago payments):** `results/proof_packets/vendor_procurement/proof_packet.html`
- **Multi-Format Nightmare Folder (XLSX + BOM CSV + DOCX + 10p CSU PDF + 300-DPI OCR scan):** `results/proof_packets/nightmare_folder/proof_packet.html`
- **BigACR Construction GMP (Texas Tech 110p UGSC + 53,058 real rows):** `results/proof_packets/bigacr_texas_tech/proof_packet.html`

### Benchmarks & Training
- `SCORECARD.md` — Complete, unfiltered master benchmark log across every run.
- `training/finetune_laya_system1.py` — Reproducible zero-leakage RTX 2060 LoRA fine-tune script (13.1 min, 811 MiB VRAM).
- `benchmarks/bigacr/` — Public construction downloader (133K rows + 110p UGSC), trap injector, grader, 4-arm & hybrid runners.
- `benchmarks/multidomain/` — 4-domain public data downloader (`download_corpora.py`), 3 declarative rulebooks (`benchmarks/multidomain/rulebooks/`), and end-to-end proof runner (`run_multidomain_proof.py`).
- `benchmarks/general/` — Terminal, 30-turn Context-Rot, 64-case Safety + Loop-Breaker, Decision 2 vs. Laya head-to-head, and Sets A–E blind third-party Exercism runners vs. `mini-swe-agent v2.4.6`.

---

## 4. Verified Results Summary (Zero Faking)

1. **4-Domain Real-Data Audit Proof (`gemini-decision-2`, `0` VRAM):**
   - **194,921** records & **346** PDF pages across 4 domains → **`121 / 121` High-Confidence (`1.0000` F1)**, **`$7,411,051.03` (`100.0%`)** recovered, **`100.0%` (`122/122`)** verified PDF page citations, `1` genuinely vague real L.A. row routed to `NEEDS_REVIEW`, **`28.58s` total wall clock**, **`$0.00237`** total API cost.
2. **System-1 Head-to-Head (Strictly Disjoint Held-Out Splits):**
   - **`gemini-decision-2` (Zero-Shot, `0` VRAM):** **`100.0%` (`500/500`)** BigACR 4-class, **`1.0000` F1 / AUC** binary `gc_creep`, **`100.0%` (`32/32`, `0%` FP, `1.0000` AUC)** Adversarial Bash Safety — `1,064` calls in `27.6s` for **`$0.0198`**.
   - **Fine-Tuned `Laya 421M` (Offline, `$0`, Apache-2.0):** **`98.0%` (`490/500`)** BigACR 4-class (`1.0000` `gc_creep` F1), **`100.0%` (`32/32`, `3.1%` FP, `1.0000` AUC)** Bash Safety — `101 rows/sec` on RTX 2060.
3. **Blind Third-Party Coding (`qwen3-coder:30b`, Frozen v4 vs. `mini-swe-agent v2.4.6`, Equal 14-Turn Cap):**
   - **Set E (10 unseen `exercism/python` tasks, `0` benchmark hints):** **`9 / 10 (90.0%)`** full solves (`148/168` unit tests) vs. `mini-swe-agent`'s `10 / 10 (100%)`, using **`11.4%` fewer prompt tokens** (`191.2K` vs `215.7K`), **`85.95%`** real Ollama KV-cache reuse, **`0`** semantic safety false positives, and **`$0.0016`** total Decision-2 cost.

---

## 5. Quickstart Commands

```bash
cd /home/dookus/.gemini/antigravity/scratch/local-system1-harness

# 1. Run full offline + v4 + ingest + rulebook + CLI + MCP test suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. Ingest ANY messy folder (.pdf/OCR, .xlsx, .csv, .docx) -> SQLite + FTS5 page store
PYTHONPATH=src python3 -m harness.cli ingest /path/to/messy_folder --out /tmp/ingested --json

# 3. Run a declarative rulebook with live Gemini Decision 2 -> clickable proof_packet.html + CSV
PYTHONPATH=src python3 -m harness.cli audit-rulebook \
  --rulebook benchmarks/multidomain/rulebooks/csu_nightmare_rulebook.json \
  --ledger /tmp/ingested/ingested_ledger.sqlite \
  --docs /tmp/ingested/documents.sqlite \
  --out-dir /tmp/proof_out \
  --backend gemini_decision_2 \
  --env-file ~/.config/patriot-voice/voice.env

# 4. Run the standalone 1-tool bash agent on any workspace
PYTHONPATH=src python3 -m harness.cli run \
  --arm full_trio --model qwen3-coder:30b --workspace /path/to/repo --task "..."
```

---

## 6. Clean Next Steps (Optional)

1. **Open the 4 `proof_packet.html` files** in Chrome/browser to review the clickable Proof Drawers (ready to show Antonia & Adrian).
2. **Run on real personal/business data:** Point `ingest_messy_folder` + a custom rulebook at PatriotOS expenses/Frazer diffs or a real contract/lease folder directly from Antigravity.
3. **Optional v4.1 tiny polish (2 fixes from Set E):** Only allow `branch_pivot` after at least one file edit or failing test, and add a 1-retry backoff on transient TLS timeouts in `GeminiDecision2Backend`.
4. **Publish (when ready):** Push repo to GitHub and upload `hf_export/laya-system1-harness-421m/` to Hugging Face.
