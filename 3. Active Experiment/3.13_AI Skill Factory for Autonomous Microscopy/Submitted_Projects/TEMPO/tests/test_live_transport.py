"""SYNTHETIC transport test for the live model path. A local stub HTTP server stands in for the Anthropic
Messages API so that the exact request/response code used by live runs (headers, body, usage parsing, budget
ledger settle) is exercised without a key or network. Nothing here is experimental evidence."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from factory import config
from factory.budget import CostLedger
from factory.providers import AnthropicProvider

SEEN = []


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append(dict(path=self.path, key=self.headers.get("x-api-key"), version=self.headers.get("anthropic-version"), body=body))
        out = json.dumps(dict(id="msg_stub", model=body["model"], stop_reason="end_turn", content=[dict(type="text", text="[5,-6]")],
                              usage=dict(input_tokens=369, output_tokens=8))).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class TestLiveTransportSynthetic(unittest.TestCase):
    def test_request_shape_usage_and_ledger(self):
        srv = HTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(config, "API_URL", f"http://127.0.0.1:{srv.server_port}/v1/messages"), \
                    mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-" + "x" * 8, "FACTORY_EFFORT": "low"}):
                ledger = CostLedger(Path(d) / "ledger.sqlite3", 0.05)
                c = AnthropicProvider(ledger=ledger).complete("Return ONLY JSON array [tilt_mrad,defocus_um]", max_tokens=64, purpose="repair")
                self.assertEqual((c.text, c.input_tokens, c.output_tokens, c.evidence_kind), ("[5,-6]", 369, 8, "live"))
                self.assertAlmostEqual(c.estimated_usd, 369 * 2e-6 + 8 * 10e-6, places=9)
                self.assertAlmostEqual(ledger.spent(), c.estimated_usd, places=9)      # reservation settled to measured tokens
            r = SEEN[-1]
            self.assertEqual((r["path"], r["version"], r["body"]["model"], r["body"]["max_tokens"]), ("/v1/messages", config.API_VERSION, config.DEFAULT_MODEL, 64))
            self.assertEqual(r["body"]["messages"][0]["role"], "user")
        finally:
            srv.shutdown()

    def test_no_key_fails_closed(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": ""}), mock.patch.object(config, "load_dotenv", lambda *a, **k: None):
            with self.assertRaises(RuntimeError):
                AnthropicProvider()


if __name__ == "__main__":
    unittest.main()
