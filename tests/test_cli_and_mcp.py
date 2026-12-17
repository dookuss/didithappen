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
    BashSandbox,
    HarnessAgent,
    HarnessConfig,
    OpenAICompatibleClient,
    System1Client,
    TreeMemory,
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

            # 3. tools/list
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
