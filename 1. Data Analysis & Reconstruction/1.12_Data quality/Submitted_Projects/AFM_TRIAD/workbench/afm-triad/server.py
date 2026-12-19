"""Local HTTP server for AFM TRIAD (stdlib only, binds 127.0.0.1)."""
from __future__ import annotations

import json
import mimetypes
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import triad_core as core

APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
ASSETS_DIR = APP_ROOT / "assets"
MAX_BODY = 260 * 1024 * 1024
VERSION = "1.0.0"


class TriadHandler(BaseHTTPRequestHandler):
    server_version = "AFM-TRIAD/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet by default
        if os.environ.get("AFM_TRIAD_VERBOSE"):
            print("[http]", fmt % args, flush=True)

    def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, obj: dict):
        self._send(status, json.dumps(obj, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

    def _serve_file(self, path: Path):
        try:
            path = path.resolve()
            if not str(path).startswith(str(APP_ROOT.resolve())):
                self._send(403, b"Forbidden", "text/plain")
                return
            if not path.is_file():
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif path.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif path.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            data = path.read_bytes()
            self._send(200, data, ctype)
        except Exception:
            self._send(500, b"Server error", "text/plain")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", "/index.html"):
            self._serve_file(STATIC_DIR / "index.html")
        elif path.startswith("/static/"):
            rel = path[len("/static/"):]
            if ".." in rel or rel.startswith("/") or "\\" in rel:
                self._send(403, b"Forbidden", "text/plain"); return
            self._serve_file(STATIC_DIR / rel)
        elif path.startswith("/assets/"):
            rel = path[len("/assets/"):]
            if ".." in rel or rel.startswith("/") or "\\" in rel:
                self._send(403, b"Forbidden", "text/plain"); return
            self._serve_file(ASSETS_DIR / rel)
        elif path == "/api/health":
            self._json(200, {"ok": True, "app": "AFM TRIAD", "version": VERSION, "modules": ["SIMULATE", "ASSESS", "RECONSTRUCT"],
                             "offline": True, "demo_inputs": "synthetic (not experimental data)"})
        elif path == "/api/defaults":
            self._json(200, {"ok": True, "version": VERSION, "fractions": core.FRACTIONS,
                             "demo_curves": int(len(core._recon_demo_cache()["test"])) if (core.DEMO_DIR / "reconstruct_demo.npz").exists() else 0})
        elif path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._send(404, b"Not found", "text/plain; charset=utf-8")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length < 0 or length > MAX_BODY:
                self._json(413, {"ok": False, "error": "Request too large (limit 260 MB including base64 upload)."})
                return
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except Exception:
                self._json(400, {"ok": False, "error": "Invalid JSON request body."})
                return
            if path == "/api/simulate":
                try:
                    out = core.run_simulate(payload)
                    self._json(200, out)
                except ValueError as exc:
                    self._json(400, {"ok": False, "error": str(exc)})
                except Exception as exc:
                    if os.environ.get("AFM_TRIAD_VERBOSE"):
                        traceback.print_exc()
                    self._json(500, {"ok": False, "error": f"Simulation failed: {type(exc).__name__}: {exc}"})
            elif path == "/api/assess":
                try:
                    out = core.run_assess(payload)
                    self._json(200, out)
                except (ValueError, KeyError) as exc:
                    self._json(400, {"ok": False, "error": str(exc) if isinstance(exc, ValueError) else f"Unsupported or unreadable NHF input: {exc}"})
                except Exception as exc:
                    if os.environ.get("AFM_TRIAD_VERBOSE"):
                        traceback.print_exc()
                    self._json(500, {"ok": False, "error": f"Assessment failed: {type(exc).__name__}: {exc}"})
            elif path == "/api/reconstruct":
                try:
                    out = core.run_reconstruct(payload)
                    self._json(200, out)
                except (ValueError, KeyError) as exc:
                    self._json(400, {"ok": False, "error": str(exc) if isinstance(exc, ValueError) else f"Unsupported or unreadable NHF input: {exc}"})
                except Exception as exc:
                    if os.environ.get("AFM_TRIAD_VERBOSE"):
                        traceback.print_exc()
                    self._json(500, {"ok": False, "error": f"Reconstruction failed: {type(exc).__name__}: {exc}"})
            elif path == "/api/shutdown":
                self._json(200, {"ok": True, "message": "AFM TRIAD is shutting down."})
                srv = getattr(self.server, "triad_server", None)
                threading.Thread(target=(srv.shutdown if srv else self.server.shutdown), daemon=True).start()
            else:
                self._json(404, {"ok": False, "error": "Unknown endpoint."})
        except Exception as exc:
            self._json(500, {"ok": False, "error": f"Server error: {type(exc).__name__}"})


def create_server(host: str = "127.0.0.1", port: int = 0) -> tuple[ThreadingHTTPServer, int]:
    httpd = ThreadingHTTPServer((host, int(port)), TriadHandler)
    httpd.daemon_threads = True
    httpd.triad_server = httpd
    actual_port = httpd.server_address[1]
    return httpd, actual_port
