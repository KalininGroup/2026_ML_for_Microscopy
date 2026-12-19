r"""01: start the digital twin. It occupies this terminal; stop it with Ctrl+C.

Same method as the official scoring: .venv/bin/python scripts/01_start_twin.py
Fast method                        : .venv/bin/python scripts/01_start_twin.py --fast
"""
import argparse
import os
import subprocess
import sys

from factory.paths import PORTS, TWIN_DIR

ap = argparse.ArgumentParser(description="Start the digital twin")
ap.add_argument("--fast", action="store_true", help="Python engine without a browser (other ports)")
a = ap.parse_args()

port, link, bench = PORTS["fast" if a.fast else "headless"]
engine = ["--engine", "python", "--no-browser"] if a.fast else ["--headless"]
# Listen on 127.0.0.1 only (the workbench can run Python)
cmd = [sys.executable, "-m", "tem_twin3", *engine, "--host", "127.0.0.1", "--web-host", "127.0.0.1",
       "--port", str(port), "--link-port", str(link), "--workbench-port", str(bench)]
print(f"Starting the twin (port {port}). Stop it with Ctrl+C", flush=True)
try:
    sys.exit(subprocess.run(cmd, cwd=TWIN_DIR, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode)
except KeyboardInterrupt:
    print("stopped")
