"""Tiny localhost-only CORS file server used ONLY by the GUI evidence capture script to supply
authorized NHF bytes to the browser's file input during automated UI testing. Not part of the app."""
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial

class H(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def log_message(self, *a):
        pass

if __name__ == "__main__":
    import sys
    root = sys.argv[1]; port = int(sys.argv[2])
    ThreadingHTTPServer(("127.0.0.1", port), partial(H, directory=root)).serve_forever()
