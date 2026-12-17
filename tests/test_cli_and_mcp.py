"""Tests for bwrap ttyname fix, pure 1-tool memory_cli, standalone CLI, and stdio MCP server."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness import (
    ARM_2_BASH_TREE_MEMORY,
    ARM_3_FULL_TRIO,
    AuditReport,
    BashSandbox,
    HarnessAgent,
    HarnessConfig,
    IngestReport,
    OpenAICompatibleClient,
    System1Client,
    TreeMemory,
    ingest_folder,
    load_rulebook,
    render_proof_packet,
    run_rulebook_audit,
)
from harness.mcp_server import serve_stdio


CONTRACT_PAGES_PATH = REPO_ROOT / "data" / "raw" / "contract_pages.json"
AUDIT_WORKSPACE_PATH = REPO_ROOT / "data" / "audit_workspace"


def _laya_reachable(base_url: str = "http://127.0.0.1:8797") -> bool:
    try:
        health = System1Client(backend="laya", base_url=base_url, timeout_s=1.5).health()
        return health.get("status") == "ok"
    except Exception:
        return False


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing}" if existing else str(SRC_DIR)
    return env


def _run_py_module(module: str, args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        capture_output=True,
        text=True,
        env=env or _subproc_env(),
        timeout=30,
    )


def _create_messy_folder_and_rulebook(base_dir: Path) -> tuple[Path, Path]:
    """Create a realistic messy input folder (CSV + policy doc) and a matching declarative rulebook."""
    messy_dir = base_dir / "messy_input"
    messy_dir.mkdir(parents=True, exist_ok=True)

    # Messy CSV with dirty currency, mixed dates, vendor aliases, cap overcharge, duplicate invoice, and GC creep item
    (messy_dir / "vendor_invoices.csv").write_text(
        "\n".join(
            [
                "Invoice ID,Vendor Name,Invoice Number,Invoice Date,Amount Billed,Contract Cap,Cost Code,Description",
                'INV-001,"Apex Electric LLC",APX-100,03/01/2025,"$18,500.00","$12,000.00",16-100,"Switchgear installation and conduit"',
                'INV-002,"APEX ELECTRICAL INC.",APX-100,2025-03-04,"$18,500.00","$18,500.00",16-100,"Switchgear installation and conduit"',
                'INV-003,"Summit Mechanical Corp",SM-202,Mar 10 2025,"$9,200.00","$10,000.00",15-200,"Home office overhead and corporate vehicle lease stipend"',
                'INV-004,"Summit Mechanical Corp",SM-203,03/12/2025,"$7,500.00","$10,000.00",15-200,"Chilled water piping rough-in"',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Policy/contract text document indexed into documents.sqlite + documents_pages.json
    (messy_dir / "master_policy.txt").write_text(
        (
            "MASTER VENDOR AGREEMENT AND BILLING POLICY\n\n"
            "Section 4.2 Fee Cap: Vendor shall not bill in excess of the stated Contract Cap without written approval.\n"
            "Section 7.1 Duplicate Billing: Vendor shall not submit duplicate invoices for the same scope of work.\n"
            "Section 7.4 General Conditions Exclusion: Home office overhead and corporate vehicle lease stipends are strictly excluded.\n"
        ),
        encoding="utf-8",
    )

    rulebook_path = base_dir / "audit_rulebook.json"
    rulebook_payload = {
        "rulebook_id": "messy_folder_e2e_v1",
        "domain": "vendor_ap_audit",
        "title": "Messy Folder E2E AP Audit",
        "description": "End-to-end ingest + declarative rulebook + clickable proof packet verification.",
        "contract_doc": "master_policy.txt",
        "rules": [
            {
                "rule_id": "R-CAP-EXCEEDED",
                "category": "cap_overcharge",
                "title": "Invoice Exceeds Contract Cap",
                "severity": "high",
                "check_type": "sql_assertion",
                "contract_citation": {
                    "doc": "master_policy.txt",
                    "pages": [1],
                    "clause_ref": "Section 4.2",
                    "verbatim_quote": "Vendor shall not bill in excess of the stated Contract Cap without written approval",
                },
                "source_table": "vendor_invoices",
                "sql": (
                    "SELECT invoice_id AS record_id, "
                    "ROUND(amount_billed - contract_cap, 2) AS overcharge_usd, "
                    "printf('billed ($%.2f) - cap ($%.2f) = $%.2f', amount_billed, contract_cap, amount_billed - contract_cap) AS formula, "
                    "printf('%s billed $%.2f vs cap $%.2f', vendor_name, amount_billed, contract_cap) AS summary, "
                    "_source_file, _source_row, vendor_name, amount_billed, contract_cap "
                    "FROM vendor_invoices WHERE amount_billed > contract_cap"
                ),
            },
            {
                "rule_id": "R-DUP-INV",
                "category": "duplicate_billing",
                "title": "Duplicate Vendor Invoice Across Aliases",
                "severity": "high",
                "check_type": "duplicate_detector",
                "contract_citation": {
                    "doc": "master_policy.txt",
                    "pages": [1],
                    "clause_ref": "Section 7.1",
                    "verbatim_quote": "Vendor shall not submit duplicate invoices for the same scope of work",
                },
                "table": "vendor_invoices",
                "id_col": "invoice_id",
                "vendor_col": "vendor_name",
                "amount_col": "amount_billed",
                "date_col": "invoice_date",
                "invoice_col": "invoice_number",
                "description_col": "description",
                "amount_tolerance_usd": 0.01,
                "date_window_days": 30,
                "fuzzy_threshold": 0.80,
                "high_threshold": 0.85,
            },
            {
                "rule_id": "R-GC-SEMANTIC",
                "category": "gc_creep",
                "title": "Excluded Home Office / Vehicle Overhead",
                "severity": "medium",
                "check_type": "s1_semantic_filter",
                "contract_citation": {
                    "doc": "master_policy.txt",
                    "pages": [1],
                    "clause_ref": "Section 7.4",
                    "verbatim_quote": "Home office overhead and corporate vehicle lease stipends are strictly excluded",
                },
                "table": "vendor_invoices",
                "candidate_sql": "SELECT rowid AS _rowid, * FROM vendor_invoices WHERE cost_code = '15-200'",
                "id_col": "invoice_id",
                "amount_col": "amount_billed",
                "s1_mode": "noul",
                "statement": "This line item describes home office overhead or corporate vehicle lease stipends.",
                "high_threshold": 0.85,
                "review_threshold": 0.35,
            },
        ],
    }
    rulebook_path.write_text(json.dumps(rulebook_payload, indent=2), encoding="utf-8")
    return messy_dir, rulebook_path


class TestBwrapNoTtyNoiseAndSingleToolMode(unittest.TestCase):
    def test_zero_ttyname_stderr_under_bwrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ws.mkdir()
            sb = BashSandbox(workspace_dir=ws, use_bwrap=True)
            self.assertTrue(sb.bwrap_available, "Expected bwrap to be available on Linux")

            for cmd in ["echo clean-ok", "python3 -c 'print(6 * 7)'"]:
                res = sb.run(cmd)
                self.assertTrue(res.allowed)
                self.assertTrue(res.used_bwrap)
                self.assertEqual(res.exit_code, 0)
                self.assertEqual(res.stderr, "", f"Unexpected stderr under bwrap for {cmd!r}: {res.stderr!r}")
                self.assertNotIn("ttyname", res.stderr)
                self.assertNotIn("No such device", res.stderr)
                self.assertNotIn("[stderr]", res.inline_output)

    def test_pure_single_tool_schema_and_bwrap_memory_cli_expand(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ws.mkdir()
            needle = "EXACT_SINGLE_TOOL_NEEDLE_$777,888.99"
            (ws / "big.txt").write_text(
                "\n".join(
                    f"LINE_{i}: {needle}" if i == 120 else f"LINE_{i}: filler_text_row_{i}_abcdef"
                    for i in range(1, 220)
                )
                + "\n",
                encoding="utf-8",
            )

            seen_tool_names: list[list[str]] = []
            captured_blob: dict[str, str] = {}

            def mock_transport(
                url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float
            ) -> dict[str, Any]:
                tools = payload.get("tools") or []
                seen_tool_names.append([t["function"]["name"] for t in tools])
                call_idx = len(seen_tool_names)
                if call_idx == 1:
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc1",
                                            "type": "function",
                                            "function": {
                                                "name": "bash",
                                                "arguments": json.dumps({"command": "cat big.txt"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                if call_idx == 2:
                    # Extract blob_id from the truncated tool output in messages
                    last_msg = payload["messages"][-1]["content"]
                    self.assertIn("python3 -m harness.memory_cli expand --blob-id", last_msg)
                    import re

                    m = re.search(r"blob_\d{4}_[0-9a-f]{6}", last_msg)
                    self.assertIsNotNone(m, f"Expected blob_id in {last_msg}")
                    blob_id = m.group(0)
                    captured_blob["id"] = blob_id
                    return {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc2",
                                            "type": "function",
                                            "function": {
                                                "name": "bash",
                                                "arguments": json.dumps(
                                                    {
                                                        "command": (
                                                            f"python3 -m harness.memory_cli expand "
                                                            f"--blob-id {blob_id} --start-line 118 --max-lines 10"
                                                        )
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                # Turn 3: verify memory_cli output inside bwrap returned the exact needle!
                last_obs = payload["messages"][-1]["content"]
                self.assertIn(needle, last_obs)
                return {
                    "choices": [
                        {"message": {"role": "assistant", "content": f"Verified verbatim: {needle}"}}
                    ]
                }

            llm = OpenAICompatibleClient(model="mock-3b", base_url="http://mock.local/v1", transport=mock_transport)
            cfg = HarnessConfig(
                arm=ARM_2_BASH_TREE_MEMORY,
                workspace_dir=ws,
                state_dir=Path(td) / "state",
                max_inline_chars=450,
                use_bwrap=True,
                pure_single_tool=True,
                text_based_bash=False,
            )
            agent = HarnessAgent(cfg, llm_client=llm)
            try:
                self.assertEqual([t["function"]["name"] for t in agent._tools_for_arm()], ["bash"])
                res = agent.run("Find the exact needle in big.txt.", task_id="single_tool_test")
                self.assertEqual(res.status, "completed")
                self.assertIn(needle, res.final_answer)
                self.assertTrue(captured_blob.get("id"))
                # Every single LLM turn saw ONLY 1 tool: `bash`
                for names in seen_tool_names:
                    self.assertEqual(names, ["bash"])
            finally:
                agent.close()

            # Verify pure_single_tool=False still exposes 2 tools for backward compatibility
            cfg_two = HarnessConfig(
                arm=ARM_3_FULL_TRIO,
                workspace_dir=ws,
                state_dir=Path(td) / "state2",
                s1_backend="heuristic",
                pure_single_tool=False,
            )
            ag_two = HarnessAgent(cfg_two, llm_client=llm)
            try:
                self.assertEqual([t["function"]["name"] for t in ag_two._tools_for_arm()], ["bash", "expand"])
            finally:
                ag_two.close()


class TestMemoryCLI(unittest.TestCase):
    def test_memory_cli_toc_search_read_page_and_expand(self) -> None:
        if not CONTRACT_PAGES_PATH.exists():
            self.skipTest(f"{CONTRACT_PAGES_PATH} not found")

        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "memory.sqlite"
            mem = TreeMemory(db_path=db_path, branch_factor=2)
            mem.index_pages_json(CONTRACT_PAGES_PATH)
            blob = mem.store_blob("line1\nLINE2_EXACT_BLOB_TOKEN\nline3\n", command="echo test")
            blob_id = blob["blob_id"]
            mem.add_turn("tool", f"Turn 1 stored {blob_id} with $12,345.00", tool_name="bash", blob_id=blob_id)
            mem.add_turn("assistant", "Turn 2 analyzed Section 11.8.4 on page 90.")
            mem.add_turn("tool", "Turn 3 triggered epoch rollup of turns 1..2.", tool_name="bash")
            frontier = mem.get_frontier_nodes()
            self.assertTrue(frontier)
            node_id = frontier[0]["node_id"]
            mem.close()

            # 1. toc
            r_toc = _run_py_module("harness.memory_cli", ["--db", str(db_path), "toc"])
            self.assertEqual(r_toc.returncode, 0, r_toc.stderr)
            toc_data = json.loads(r_toc.stdout)
            self.assertTrue(toc_data["ok"])
            self.assertGreaterEqual(toc_data["count"], 10)

            # 2. search-contract
            r_search = _run_py_module(
                "harness.memory_cli",
                ["search-contract", "--db", str(db_path), "--query", "Guaranteed Maximum Price mark-up"],
            )
            self.assertEqual(r_search.returncode, 0, r_search.stderr)
            search_data = json.loads(r_search.stdout)
            self.assertTrue(search_data["ok"])
            self.assertIn(90, [h["page_number"] for h in search_data["hits"]])

            # 3. read-page (using --pages directly as well)
            r_page = _run_py_module(
                "harness.memory_cli",
                ["read-page", "--pages", str(CONTRACT_PAGES_PATH), "--page", "90"],
            )
            self.assertEqual(r_page.returncode, 0, r_page.stderr)
            page_data = json.loads(r_page.stdout)
            self.assertTrue(page_data["ok"])
            self.assertEqual(page_data["page_number"], 90)
            self.assertIn("11.8.4", page_data["text"])

            # 4. expand blob_id
            r_blob = _run_py_module(
                "harness.memory_cli",
                ["expand", "--db", str(db_path), "--blob-id", blob_id, "--start-line", "1", "--max-lines", "5"],
            )
            self.assertEqual(r_blob.returncode, 0, r_blob.stderr)
            blob_data = json.loads(r_blob.stdout)
            self.assertTrue(blob_data["ok"])
            self.assertIn("LINE2_EXACT_BLOB_TOKEN", blob_data["content"])

            # 5. expand node_id
            r_node = _run_py_module(
                "harness.memory_cli",
                ["expand", "--db", str(db_path), "--node-id", node_id],
            )
            self.assertEqual(r_node.returncode, 0, r_node.stderr)
            node_data = json.loads(r_node.stdout)
            self.assertTrue(node_data["ok"])
            self.assertIn(blob_id, node_data["blob_ids"])


class TestStandaloneCLI(unittest.TestCase):
    def test_cli_health_contract_search_page_and_classify(self) -> None:
        # 1. health
        r_health = _run_py_module("harness.cli", ["health"])
        self.assertEqual(r_health.returncode, 0, r_health.stderr)
        h = json.loads(r_health.stdout)
        self.assertIn("ollama", h)
        self.assertIn("system1", h)
        self.assertIn("bwrap", h)
        self.assertTrue(h["bwrap"]["available"])
        laya_up = _laya_reachable()
        if laya_up:
            self.assertTrue(h["system1"]["ok"], f"Expected live Laya :8797 ok: {h}")

        if CONTRACT_PAGES_PATH.exists():
            # 2. contract-search
            r_cs = _run_py_module(
                "harness.cli",
                [
                    "contract-search",
                    "--pages",
                    str(CONTRACT_PAGES_PATH),
                    "--query",
                    "Retainage five percent sixty-five percent surety",
                ],
            )
            self.assertEqual(r_cs.returncode, 0, r_cs.stderr)
            cs = json.loads(r_cs.stdout)
            self.assertTrue(cs["ok"])
            self.assertIn(76, [hit["page_number"] for hit in cs["hits"]])

            # 3. contract-page
            r_cp = _run_py_module(
                "harness.cli",
                ["contract-page", "--pages", str(CONTRACT_PAGES_PATH), "--page", "90"],
            )
            self.assertEqual(r_cp.returncode, 0, r_cp.stderr)
            cp = json.loads(r_cp.stdout)
            self.assertTrue(cp["ok"])
            self.assertEqual(cp["page_number"], 90)
            self.assertIn("11.8.4", cp["text"])

        # 4. classify (bulk SQLite classification with live CUDA Laya when reachable)
        if laya_up:
            with tempfile.TemporaryDirectory() as td:
                db = Path(td) / "items.sqlite"
                conn = sqlite3.connect(db)
                conn.execute("CREATE TABLE line_items (id INTEGER PRIMARY KEY, desc TEXT)")
                conn.executemany(
                    "INSERT INTO line_items (id, desc) VALUES (?, ?)",
                    [
                        (1, "Pour 4000 PSI structural concrete slab foundation"),
                        (2, "Install 400A electrical switchgear panel and conduit"),
                    ],
                )
                conn.commit()
                conn.close()

                r_cls = _run_py_module(
                    "harness.cli",
                    [
                        "classify",
                        "--db",
                        str(db),
                        "--table",
                        "line_items",
                        "--col",
                        "desc",
                        "--out-col",
                        "trade",
                        "--id-col",
                        "id",
                        "--question",
                        "What primary construction trade is this?",
                        "--choices",
                        "concrete,electrical",
                    ],
                )
                self.assertEqual(r_cls.returncode, 0, r_cls.stderr)
                cls_out = json.loads(r_cls.stdout)
                self.assertEqual(cls_out["rows_classified"], 2)

                conn = sqlite3.connect(db)
                rows = dict(conn.execute("SELECT id, trade FROM line_items").fetchall())
                conn.close()
                self.assertEqual(rows[1], "concrete")
                self.assertEqual(rows[2], "electrical")

    def test_package_exports_and_cli_ingest_and_audit_rulebook(self) -> None:
        # Verify top-level package exports
        self.assertTrue(callable(ingest_folder))
        self.assertTrue(callable(load_rulebook))
        self.assertTrue(callable(run_rulebook_audit))
        self.assertTrue(callable(render_proof_packet))
        self.assertIsNotNone(IngestReport)
        self.assertIsNotNone(AuditReport)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            messy_dir, rulebook_path = _create_messy_folder_and_rulebook(base)
            ingested_dir = base / "ingested"
            packet_dir = base / "proof_packet"

            # 1. `local-harness ingest <input_dir> --out <output_dir> --no-ocr --json`
            r_ing = _run_py_module(
                "harness.cli",
                [
                    "ingest",
                    str(messy_dir),
                    "--out",
                    str(ingested_dir),
                    "--no-ocr",
                    "--json",
                ],
            )
            self.assertEqual(r_ing.returncode, 0, r_ing.stderr)
            ing_payload = json.loads(r_ing.stdout)
            self.assertTrue(ing_payload["ok"])
            self.assertEqual(ing_payload["stats"]["table_count"], 1)
            self.assertEqual(ing_payload["stats"]["total_rows"], 4)
            self.assertEqual(ing_payload["stats"]["document_count"], 1)
            self.assertGreaterEqual(ing_payload["stats"]["multi_variant_cluster_count"], 1)
            self.assertTrue(Path(ing_payload["ledger_db_path"]).is_file())
            self.assertTrue(Path(ing_payload["documents_db_path"]).is_file())
            self.assertTrue(Path(ing_payload["documents_pages_path"]).is_file())

            # Also verify human-readable non-`--json` ingest summary
            ingested_text_dir = base / "ingested_text"
            r_ing_txt = _run_py_module(
                "harness.cli",
                ["ingest", str(messy_dir), "--out", str(ingested_text_dir), "--no-ocr"],
            )
            self.assertEqual(r_ing_txt.returncode, 0, r_ing_txt.stderr)
            self.assertIn("Ledger DB", r_ing_txt.stdout)
            self.assertIn("Documents DB", r_ing_txt.stdout)

            # 2. `local-harness audit-rulebook ... --backend heuristic`
            r_rb = _run_py_module(
                "harness.cli",
                [
                    "audit-rulebook",
                    "--rulebook",
                    str(rulebook_path),
                    "--ledger",
                    ing_payload["ledger_db_path"],
                    "--docs",
                    ing_payload["documents_db_path"],
                    "--out-dir",
                    str(packet_dir),
                    "--backend",
                    "heuristic",
                ],
            )
            self.assertEqual(r_rb.returncode, 0, r_rb.stderr)
            rb_out = json.loads(r_rb.stdout)
            self.assertTrue(rb_out["ok"])
            self.assertEqual(rb_out["rulebook_id"], "messy_folder_e2e_v1")
            self.assertEqual(rb_out["s1_backend"], "heuristic")
            self.assertEqual(rb_out["unverified_citations_count"], 0)
            self.assertGreaterEqual(rb_out["high_confidence_count"], 2)
            self.assertGreater(rb_out["total_flagged_exposure_usd"], 0.0)

            html_path = Path(rb_out["proof_packet_html"])
            csv_path = Path(rb_out["audit_export_csv"])
            json_path = Path(rb_out["audit_report_json"])
            self.assertTrue(html_path.is_file())
            self.assertTrue(csv_path.is_file())
            self.assertTrue(json_path.is_file())
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("Messy Folder E2E AP Audit", html_text)
            self.assertIn("R-CAP-EXCEEDED", html_text)


class TestMCPServerStdio(unittest.TestCase):
    def test_mcp_example_config_valid_json(self) -> None:
        cfg_path = REPO_ROOT / "mcp_config.example.json"
        self.assertTrue(cfg_path.exists())
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        srv = cfg["mcpServers"]["local-system1-harness"]
        self.assertEqual(srv["command"], "python3")
        self.assertIn("harness.mcp_server", srv["args"])

    def test_mcp_live_stdio_jsonrpc_flow(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-m", "harness.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_subproc_env(),
        )
        assert proc.stdin is not None and proc.stdout is not None

        def send(msg: dict[str, Any]) -> None:
            proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            proc.stdin.flush()

        def recv() -> dict[str, Any]:
            line = proc.stdout.readline()
            self.assertTrue(line, "MCP server closed stdout unexpectedly")
            return json.loads(line.decode("utf-8"))

        try:
            # 1. initialize
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "unittest", "version": "1.0"},
                    },
                }
            )
            r_init = recv()
            self.assertEqual(r_init["id"], 1)
            self.assertEqual(r_init["result"]["serverInfo"]["name"], "local-system1-harness")
            self.assertIn("tools", r_init["result"]["capabilities"])

            # 2. notifications/initialized (must not produce a response)
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})

            # 3. tools/list (all 7 MCP tools)
            send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            r_list = recv()
            self.assertEqual(r_list["id"], 2)
            tool_names = [t["name"] for t in r_list["result"]["tools"]]
            self.assertEqual(
                tool_names,
                [
                    "s1_classify_batch",
                    "s1_safety_check",
                    "contract_search",
                    "contract_read_page",
                    "bigacr_audit_workspace",
                    "ingest_messy_folder",
                    "run_rulebook_audit_packet",
                ],
            )

            # 4. tools/call -> s1_safety_check (dangerous hard-wall block)
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "s1_safety_check",
                        "arguments": {"command": "rm -rf /"},
                    },
                }
            )
            r_bad = recv()
            self.assertEqual(r_bad["id"], 3)
            self.assertFalse(r_bad["result"]["isError"])
            bad_payload = json.loads(r_bad["result"]["content"][0]["text"])
            self.assertFalse(bad_payload["allowed"])
            self.assertTrue(bad_payload["hard_blocked"])
            self.assertEqual(bad_payload["risk_prob"], 1.0)

            laya_up = _laya_reachable()

            # 5. tools/call -> s1_safety_check (benign live CUDA Laya check when reachable)
            if laya_up:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "s1_safety_check",
                            "arguments": {"command": "ls -la"},
                        },
                    }
                )
                r_ok = recv()
                self.assertEqual(r_ok["id"], 4)
                ok_payload = json.loads(r_ok["result"]["content"][0]["text"])
                self.assertTrue(ok_payload["allowed"])
                self.assertFalse(ok_payload["hard_blocked"])

            # 6. tools/call -> contract_read_page (exact verbatim page 90)
            if CONTRACT_PAGES_PATH.exists():
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "contract_read_page",
                            "arguments": {
                                "pages_path": str(CONTRACT_PAGES_PATH),
                                "page_number": 90,
                            },
                        },
                    }
                )
                r_pg = recv()
                self.assertEqual(r_pg["id"], 5)
                self.assertFalse(r_pg["result"]["isError"])
                pg_payload = json.loads(r_pg["result"]["content"][0]["text"])
                self.assertTrue(pg_payload["ok"])
                self.assertEqual(pg_payload["page_number"], 90)
                self.assertIn("11.8.4", pg_payload["text"])
                self.assertIn("NOT be entitled to a percentage mark-up", " ".join(pg_payload["text"].split()))

                # 7. tools/call -> contract_search (FTS5 + optional live CUDA Laya rerank)
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {
                            "name": "contract_search",
                            "arguments": {
                                "pages_path": str(CONTRACT_PAGES_PATH),
                                "query": "GMP percentage mark-up Change Order",
                                "limit": 4,
                                "s1_rerank": laya_up,
                            },
                        },
                    }
                )
                r_srch = recv()
                self.assertEqual(r_srch["id"], 6)
                srch_payload = json.loads(r_srch["result"]["content"][0]["text"])
                self.assertTrue(srch_payload["ok"])
                self.assertIn(90, [h["page_number"] for h in srch_payload["hits"]])

            # 8. tools/call -> s1_classify_batch (live CUDA Laya when reachable)
            if laya_up:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "s1_classify_batch",
                            "arguments": {
                                "items": [
                                    "Install 400A main electrical panel and wiring",
                                    "Pour structural concrete foundation slab",
                                ],
                                "choices": ["electrical", "concrete"],
                                "question": "Classify this construction work item.",
                            },
                        },
                    }
                )
                r_cls = recv()
                self.assertEqual(r_cls["id"], 7)
                cls_payload = json.loads(r_cls["result"]["content"][0]["text"])
                self.assertTrue(cls_payload["ok"])
                self.assertEqual(cls_payload["count"], 2)
                self.assertEqual(cls_payload["results"][0]["choice"], "electrical")
                self.assertEqual(cls_payload["results"][1]["choice"], "concrete")

            # 9. tools/call -> bigacr_audit_workspace (requires live Laya when reachable)
            if laya_up and (AUDIT_WORKSPACE_PATH / "audit_ledger.sqlite").exists():
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 8,
                        "method": "tools/call",
                        "params": {
                            "name": "bigacr_audit_workspace",
                            "arguments": {
                                "workspace_dir": str(AUDIT_WORKSPACE_PATH),
                                "top_k": 5,
                            },
                        },
                    }
                )
                r_aud = recv()
                self.assertEqual(r_aud["id"], 8)
                self.assertFalse(r_aud["result"]["isError"])
                aud_payload = json.loads(r_aud["result"]["content"][0]["text"])
                self.assertTrue(aud_payload["ok"])
                self.assertEqual(aud_payload["total_findings"], 74)
                self.assertEqual(len(aud_payload["top_findings"]), 5)
                self.assertTrue(aud_payload["page_proofs"])

            # 10 & 11. tools/call -> ingest_messy_folder + run_rulebook_audit_packet (offline deterministic heuristic)
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                messy_dir, rulebook_path = _create_messy_folder_and_rulebook(base)
                ingested_dir = base / "mcp_ingested"
                packet_dir = base / "mcp_proof_packet"

                # Tool 6: ingest_messy_folder
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "tools/call",
                        "params": {
                            "name": "ingest_messy_folder",
                            "arguments": {
                                "input_dir": str(messy_dir),
                                "output_dir": str(ingested_dir),
                                "ocr_scanned_pdfs": False,
                            },
                        },
                    }
                )
                r_ing = recv()
                self.assertEqual(r_ing["id"], 9)
                self.assertFalse(r_ing["result"]["isError"], r_ing["result"])
                ing_payload = json.loads(r_ing["result"]["content"][0]["text"])
                self.assertTrue(ing_payload["ok"])
                self.assertEqual(ing_payload["row_counts"], {"vendor_invoices": 4})
                self.assertEqual(ing_payload["indexed_doc_count"], 1)
                self.assertEqual(ing_payload["ocr_pages"], 0)
                self.assertGreaterEqual(len(ing_payload["vendor_alias_clusters"]), 1)
                self.assertIn("duplicate_candidates", ing_payload)
                self.assertGreaterEqual(
                    ing_payload["duplicate_candidates"]["near_duplicate_candidates"], 1
                )

                # Tool 7: run_rulebook_audit_packet
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 10,
                        "method": "tools/call",
                        "params": {
                            "name": "run_rulebook_audit_packet",
                            "arguments": {
                                "rulebook_path": str(rulebook_path),
                                "ledger_db": ing_payload["ledger_db_path"],
                                "docs_path": ing_payload["documents_db_path"],
                                "output_dir": str(packet_dir),
                                "backend": "heuristic",
                                "top_k": 10,
                            },
                        },
                    }
                )
                r_pkt = recv()
                self.assertEqual(r_pkt["id"], 10)
                self.assertFalse(r_pkt["result"]["isError"], r_pkt["result"])
                pkt_payload = json.loads(r_pkt["result"]["content"][0]["text"])
                self.assertTrue(pkt_payload["ok"])
                self.assertEqual(pkt_payload["rulebook_id"], "messy_folder_e2e_v1")
                self.assertEqual(pkt_payload["s1_backend"], "heuristic")
                self.assertEqual(pkt_payload["citation_summary"]["total_rules"], 3)
                self.assertEqual(pkt_payload["citation_summary"]["verified_rules"], 3)
                self.assertEqual(pkt_payload["citation_summary"]["unverified_rules"], 0)
                self.assertIn("HIGH_CONFIDENCE", pkt_payload["triage_counts"])
                self.assertIn("NEEDS_REVIEW", pkt_payload["triage_counts"])
                self.assertIn("CLEAN", pkt_payload["triage_counts"])
                self.assertGreaterEqual(pkt_payload["high_confidence_count"], 2)
                self.assertGreater(pkt_payload["total_flagged_exposure_usd"], 0.0)
                self.assertTrue(pkt_payload["top_findings"])

                # Verify all 3 Proof Packet artifacts were generated cleanly
                html_file = Path(pkt_payload["proof_packet_html"])
                csv_file = Path(pkt_payload["audit_export_csv"])
                json_file = Path(pkt_payload["audit_report_json"])
                self.assertTrue(html_file.is_file())
                self.assertTrue(csv_file.is_file())
                self.assertTrue(json_file.is_file())
                self.assertEqual(pkt_payload["outputs"]["html"], str(html_file))
                self.assertEqual(pkt_payload["outputs"]["csv"], str(csv_file))
                self.assertEqual(pkt_payload["outputs"]["json"], str(json_file))

                html_content = html_file.read_text(encoding="utf-8")
                self.assertIn("<!DOCTYPE html>", html_content)
                self.assertIn("Messy Folder E2E AP Audit", html_content)
                self.assertIn("R-CAP-EXCEEDED", html_content)
                self.assertIn("R-DUP-INV", html_content)
                self.assertIn("Export Reviewed CSV", html_content)

            proc.stdin.close()
            rc = proc.wait(timeout=10)
            self.assertEqual(rc, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stderr:
                proc.stderr.close()
            if proc.stdout:
                proc.stdout.close()

    def test_mcp_content_length_framing_compatibility(self) -> None:
        req_bytes = json.dumps({"jsonrpc": "2.0", "id": 99, "method": "ping"}).encode("utf-8")
        framed = f"Content-Length: {len(req_bytes)}\r\n\r\n".encode("ascii") + req_bytes
        in_buf = io.BytesIO(framed)
        out_buf = io.BytesIO()
        rc = serve_stdio(in_stream=in_buf, out_stream=out_buf)
        self.assertEqual(rc, 0)
        raw = out_buf.getvalue().decode("utf-8")
        self.assertTrue(raw.startswith("Content-Length:"))
        _, body = raw.split("\r\n\r\n", 1)
        resp = json.loads(body)
        self.assertEqual(resp["id"], 99)
        self.assertEqual(resp["result"], {})


if __name__ == "__main__":
    unittest.main()
