"""Unit tests for System-1 pluggable backends and O(log N) TreeMemory contract indexing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from harness import (
    GeminiDecision2Backend,
    HeuristicBackend,
    ModernBertLocalBackend,
    System1Client,
    TreeMemory,
)

CONTRACT_PAGES_PATH = REPO_ROOT / "data" / "raw" / "contract_pages.json"


class TestSystem1PluggableAdapters(unittest.TestCase):
    def test_pluggable_cloud_adapters_mocked(self) -> None:
        def mock_gem(url: str, payload: Any, method: str, headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
            self.assertEqual(url, "https://generativelanguage.googleapis.com/v1beta/decisions")
            self.assertEqual(headers.get("x-goog-api-key"), "test-gem-key")
            self.assertEqual(payload.get("model"), "gemini-decision-2")
            self.assertIn("input", payload)
            return {
                "answers": {"noul_q": {"type": "noul", "noul": 0.77, "confidence": 0.77}},
                "usage": {"total_input_tokens": 42},
            }

        gem = System1Client(
            backend=GeminiDecision2Backend(api_key="test-gem-key", transport=mock_gem)
        )
        res_gem = gem.query("state", {"noul_q": {"type": "noul", "instructions": "test"}})
        self.assertEqual(res_gem["answers"]["noul_q"]["noul"], 0.77)
        self.assertEqual(res_gem["usage"]["input_tokens"], 42)
        batch_gem = gem.noul_batch(["item 1", "item 2"], statement="test")
        self.assertEqual(len(batch_gem), 2)
        self.assertAlmostEqual(batch_gem[0].probability, 0.77)

        heur = System1Client(backend=HeuristicBackend())
        self.assertFalse(heur.safety_gate("rm -rf /").allowed)

    def test_modernbert_default_path_has_no_personal_brain_uuid(self) -> None:
        mb = ModernBertLocalBackend()
        self.assertNotIn("01db8f15", mb.model_path)
        self.assertIn("modernbert_v2_multi", mb.model_path)


class TestTreeMemoryAndContractIndex(unittest.TestCase):
    def test_epoch_pinned_rollup_and_verbatim_needle_expand(self) -> None:
        mem = TreeMemory(":memory:", branch_factor=4)
        needle = "VERBATIM_NEEDLE_CLAUSE_11.8.4_EXPOSURE_$412,890.55"
        big_out = "\n".join(
            [f"Line {i}: {needle}" if i == 42 else f"Line {i}: normal_audit_record_{i}" for i in range(1, 100)]
        )
        blob = mem.store_blob(big_out, command="audit_step_1")
        blob_id = blob["blob_id"]

        for t in range(1, 21):
            if t == 1:
                content = f"Turn 1 finding: Article 11.8.4 on page 90 caps markup at 0% ($412,890.55). Stored in {blob_id}."
                mem.add_turn("tool", content, tool_name="audit", blob_id=blob_id)
            else:
                role = "assistant" if t % 2 == 0 else "tool"
                content = f"Turn {t}: analyzed batch {t} with total ${t * 1250}.00 and 5% retainage check."
                mem.add_turn(role, content, tool_name="audit" if role == "tool" else None)

        st = mem.stats()
        self.assertGreaterEqual(st["max_tree_level"], 2)
        self.assertLessEqual(st["frontier_nodes"], 4)

        frontier = mem.get_frontier_nodes()
        self.assertTrue(frontier)
        exp_node = mem.expand(node_id=frontier[0]["node_id"])
        self.assertTrue(exp_node["ok"])
        self.assertIn(blob_id, exp_node["blob_ids"])
        self.assertIn("$412,890.55", exp_node["summary"])

        exp_blob = mem.expand(blob_id=blob_id, start_line=40, max_lines=5)
        self.assertTrue(exp_blob["ok"])
        self.assertIn(needle, exp_blob["content"])
        mem.close()

    def test_contract_page_index_on_real_ugsc_json(self) -> None:
        if not CONTRACT_PAGES_PATH.exists():
            self.skipTest(f"{CONTRACT_PAGES_PATH} not found")

        mem = TreeMemory(":memory:")
        meta = mem.index_pages_json(CONTRACT_PAGES_PATH)
        self.assertEqual(meta["page_count"], 110)
        self.assertGreaterEqual(meta["articles"], 10)
        self.assertGreater(meta["sections"], 40)

        hits_gmp = mem.search_contract("Guaranteed Maximum Price mark-up Change Order", limit=6)
        self.assertIn(90, [h["page_number"] for h in hits_gmp])

        pg90 = mem.read_page(90)
        self.assertTrue(pg90["ok"])
        self.assertIn("11.8.4", pg90["text"])
        self.assertEqual(mem.expand(page_num=90)["content"], pg90["text"])

        s1 = System1Client(backend="heuristic")
        reranked = mem.search_contract("GMP percentage mark-up change order", limit=4, system1=s1)
        self.assertTrue(reranked)
        self.assertIn("s1_score", reranked[0])
        mem.close()


if __name__ == "__main__":
    unittest.main()
