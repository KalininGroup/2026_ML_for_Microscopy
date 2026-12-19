"""Open the local viewer or reconstruct Mystery A from the organizer kit."""

import argparse
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
import tempfile
from pathlib import Path
import webbrowser

ROOT = Path(__file__).resolve().parent


class Viewer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path not in ("/", "/index.html"):
            self.send_error(404)
            return
        data = (ROOT / "index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("app", "fit"), nargs="?", default="app")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--kit", type=Path, default=ROOT / "data/kit")
    parser.add_argument("--simulator", type=Path, default=ROOT / "data/TEM-view")
    args = parser.parse_args()
    if args.mode == "app":
        with ThreadingHTTPServer(("127.0.0.1", 0), Viewer) as server:
            url = f"http://127.0.0.1:{server.server_port}/"
            print(url, flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return
    kit = args.kit.resolve()
    data = kit / "challenges/01-twin-vs-reality"
    for file in (
        data / "score_profile.py",
        kit / "kit/temview_kit/__init__.py",
        args.simulator / "js/sim.js",
    ):
        if not file.is_file():
            parser.error(f"Missing dependency: {file}")
    os.environ["TEMVIEW_ROOT"] = str(args.simulator.resolve())
    os.environ["CHALLENGE_ROOT"] = str(data)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path[:0] = [str(ROOT / "src"), str(kit / "kit"), str(data)]
    from reconstruct import run

    (ROOT / "results").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=ROOT / "results"))
    run(out)
    print(out / "index.html")


if __name__ == "__main__":
    main()
