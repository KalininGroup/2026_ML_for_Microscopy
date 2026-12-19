"""Double-click entry point for AFM TRIAD (development and PyInstaller entry).

Starts the local server on 127.0.0.1, opens the default browser, and exits cleanly when the
user presses 'Quit AFM TRIAD' in the interface (POST /api/shutdown) or sends Ctrl+C.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description="AFM TRIAD local offline workbench")
    ap.add_argument("--port", type=int, default=0, help="optional fixed localhost port (default: free port)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the default browser")
    ap.add_argument("--ready-file", default="", help="write a JSON file with url/port when server is ready")
    args = ap.parse_args(argv)
    import server
    httpd, port = server.create_server("127.0.0.1", args.port)
    url = f"http://127.0.0.1:{port}/"
    if args.ready_file:
        try:
            Path(args.ready_file).write_text(json.dumps({"url": url, "port": port, "pid": os.getpid()}), encoding="utf-8")
        except Exception:
            pass
    try:
        print(f"AFM_TRIAD_READY {url}", flush=True)
    except Exception:
        pass
    if not args.no_browser:
        def _open():
            time.sleep(0.8)
            try:
                webbrowser.open(url)
            except Exception:
                pass
        threading.Thread(target=_open, daemon=True).start()
    try:
        httpd.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            httpd.server_close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
