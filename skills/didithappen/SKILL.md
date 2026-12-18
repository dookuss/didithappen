---
name: didithappen
description: >-
  Run DidItHappen forensic document and ledger audits: ingest messy folders of PDFs/OCR scans,
  XLSX, CSV, and DOCX into normalized SQLite + FTS5 stores, validate declarative rulebooks, and
  generate offline clickable proof_packet.html reports with verified verbatim PDF citations.
---

# DidItHappen Forensic Audit Workflow

Use DidItHappen whenever the user wants to verify messy spreadsheets, invoices, logs, deadlines,
or text records against governing contracts, policies, or guidelines with verbatim PDF page proofs.

## Standard 4-Step Flow
1. **Ingest:** Call `ingest_messy_folder` (or `didithappen ingest <dir> --out <out_dir> --json`) to
   normalize all `.pdf` (auto-OCR fallback), `.xlsx`, `.csv`, `.docx`, and `.json` files into
   `ingested_ledger.sqlite` (including `_entity_clusters`, `_document_pages`, `_document_sections`)
   and `documents.sqlite` (FTS5).
2. **Draft / Select Rulebook:** Inspect governing clauses via `contract_search` / `contract_read_page`
   (or `harness.rulebook_creator`) and start from a template in `examples/rulebooks/`
   (`sql_assertion`, `duplicate_detector`, `cross_table_deadline`, `s1_semantic_filter`). Always
   present proposed rules to the user for approval on new domains.
3. **Validate:** Call `validate_rulebook` (or `didithappen validate-rulebook --rulebook ... --ledger ...`)
   to confirm schema v1.0 validity and verify all referenced tables/columns exist before running.
4. **Audit & Proof Packet:** Call `run_rulebook_audit_packet` (or `didithappen audit-rulebook --strict`)
   to produce `proof_packet.html`, formula-safe `audit_export.csv`, and SHA-256 `audit_report.json`.
   Always check `failed_rules_count == 0` and distinguish `HIGH_CONFIDENCE` vs `NEEDS_REVIEW`.
