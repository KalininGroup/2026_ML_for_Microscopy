"""Loopback transport adapted from the team's Challenge 1.1 viewer."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from uuid import uuid4
from .session import Session, Settings

ROOT = Path(__file__).parent
FILES = {
    "": "text/html; charset=utf-8",
    "app.js": "text/javascript",
    "style.css": "text/css",
}


class Server(ThreadingHTTPServer):
    def __init__(self, port):
        super().__init__(("127.0.0.1", port), Handler)
        self.origin = f"http://127.0.0.1:{self.server_port}"
        self.lock = threading.Lock()
        self.session = None
        self.key = None


class Handler(BaseHTTPRequestHandler):
    def log_request(self, *args):
        pass

    def send(self, data, kind="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        return "http://" + self.headers.get("Host", "") == self.server.origin

    def do_GET(self):
        key = self.path[1:]
        if not self.local() or key not in FILES:
            return self.send_error(404)
        self.send((ROOT / (key or "index.html")).read_bytes(), FILES[key])

    def do_POST(self):
        if (
            not self.local()
            or self.headers.get("Origin") != self.server.origin
            or self.headers.get("X-Local-App") != "1"
        ):
            return self.send_error(403)
        if self.path != "/scan":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 2048 or self.headers.get("Transfer-Encoding"):
                raise ValueError("Invalid request length.")
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                raise ValueError("Expected an object.")
            with self.server.lock:
                action = req.get("action")
                if action == "start":
                    self.server.session = Session(Settings(**req["settings"]))
                    self.server.key = uuid4().hex
                    result = self.server.session.report(0)
                elif not self.server.session or self.server.key != req.get("key"):
                    raise ValueError("Scan replaced. Start a new scan.")
                elif action == "export":
                    return self.send(
                        self.server.session.export(), "application/octet-stream"
                    )
                else:
                    if req.get("offset") != self.server.session.n:
                        raise ValueError("Scan out of sync. Restart.")
                    result = self.server.session.step(action)
                data = json.dumps(
                    dict(result, key=self.server.key), allow_nan=False
                ).encode()
        except (ValueError, TypeError, KeyError) as exc:
            return self.send(json.dumps(dict(error=str(exc))).encode(), status=400)
        except Exception as exc:
            return self.send(json.dumps(dict(error=str(exc))).encode(), status=500)
        self.send(data)
