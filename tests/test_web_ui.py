"""Tests for the zero-dependency offline local web UI (`src/harness/web_ui.py`)."""

from __future__ import annotations

import base64
import http.client
import http.server
import json
import threading
import unittest

from harness.web_ui import DidItHappenUIApp, make_handler, sanitize_upload_filename


class TestDidItHappenWebUI(unittest.TestCase):
    def test_sanitize_upload_filename_blocks_traversal(self) -> None:
        self.assertEqual(sanitize_upload_filename("../../etc/passwd"), "passwd")
        self.assertEqual(sanitize_upload_filename(".."), "upload.bin")
        self.assertEqual(sanitize_upload_filename("contract (final) v2.pdf"), "contract _final_ v2.pdf")

    def test_end_to_end_http_ingest_audit_and_csrf_guard(self) -> None:
        app = DidItHappenUIApp()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            # 1. GET / serves zero-CDN HTML with offline ModernBERT v2 + Ollama option
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/")
            r = conn.getresponse()
            body = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("DidItHappen", body)
            self.assertIn("Private · Offline ($0.00)", body)
            self.assertIn("Check My Bills", body)
            self.assertIn("ModernBERT v2 + Ollama", body)
            self.assertNotIn("https://", body)
            conn.close()

            # 2. POST without CSRF token is rejected with 403
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/api/ingest", body=b"{}", headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            r.read()
            self.assertEqual(r.status, 403)
            conn.close()

            # 3. Real ingest -> audit -> artifact download over HTTP
            contract_txt = "SECTION 3.2 RATE CAP. Hourly rates shall not exceed $150.00 per hour without written approval."
            csv_txt = "invoice_id,vendor,hourly_rate,hours\nINV-1,Acme,125.0,4\nINV-2,Acme,210.0,5\n"
            ingest_payload = {
                "files": [
                    {"name": "msa.txt", "role": "contract", "content_b64": base64.b64encode(contract_txt.encode()).decode()},
                    {"name": "bills.csv", "role": "other", "content_b64": base64.b64encode(csv_txt.encode()).decode()},
                ],
                "ocr": False,
            }
            headers = {
                "Content-Type": "application/json",
                "X-DidItHappen-Token": app.csrf_token,
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("POST", "/api/ingest", body=json.dumps(ingest_payload).encode(), headers=headers)
            r = conn.getresponse()
            ing_res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(r.status, 200)
            self.assertTrue(ing_res["ok"])
            sid = ing_res["session_id"]
            conn.close()

            rb = {
                "schema_version": "1.0",
                "rulebook_id": "ui_smoke_v1",
                "domain": "legal",
                "title": "UI Smoke",
                "contract_doc": "msa.txt",
                "rules": [
                    {
                        "rule_id": "R-RATE",
                        "title": "Hourly Rate Cap $150",
                        "category": "rate_cap",
                        "severity": "high",
                        "check_type": "sql_assertion",
                        "sql": "SELECT invoice_id AS record_id, (hourly_rate - 150.0) * hours AS overcharge_usd FROM bills WHERE hourly_rate > 150.0",
                        "contract_citation": {
                            "doc": "msa.txt",
                            "clause_ref": "Section 3.2",
                            "pages": [1],
                            "verbatim_quote": "Hourly rates shall not exceed $150.00 per hour without written approval.",
                        },
                    }
                ],
            }
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/api/audit",
                body=json.dumps({"session_id": sid, "rulebook": rb, "backend": "heuristic"}).encode(),
                headers=headers,
            )
            r = conn.getresponse()
            aud_res = json.loads(r.read().decode("utf-8"))
            self.assertEqual(r.status, 200)
            self.assertTrue(aud_res["ok"])
            self.assertEqual(aud_res["high_confidence_count"], 1)
            self.assertAlmostEqual(aud_res["total_flagged_exposure_usd"], 300.0, places=2)
            self.assertEqual(aud_res["verified_citations_count"], 1)
            self.assertEqual(len(aud_res["findings"]), 1)
            conn.close()

            # 4. Download real proof_packet.html artifact
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request("GET", aud_res["artifact_urls"]["html"])
            r = conn.getresponse()
            packet_html = r.read().decode("utf-8")
            self.assertEqual(r.status, 200)
            self.assertIn("INV-2", packet_html)
            self.assertIn("Content-Security-Policy", packet_html)
            conn.close()
        finally:
            server.shutdown()
            server.server_close()
            app.close()


if __name__ == "__main__":
    unittest.main()
