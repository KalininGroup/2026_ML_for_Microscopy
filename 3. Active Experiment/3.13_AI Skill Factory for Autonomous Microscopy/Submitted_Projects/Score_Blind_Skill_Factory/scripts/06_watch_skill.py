r"""06: open the twin's screen in a browser and watch a skill run. Keeps no record.

  .venv/bin/python scripts/06_watch_skill.py tem_autofocus
  .venv/bin/python scripts/06_watch_skill.py center_c2_aperture --skill results/factory_runs/<run>/skills/center_c2_aperture.py

The images the skill takes appear in the ACQUIRED IMAGES panel. The screen stays after the skill ends; press Enter to close.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

from factory.paths import SKILLS, TWIN_DIR
from factory.twin import _stop, bench

PORT, LINK, BENCH, PAGE = 7604, 8857, 8860, 8861      # ports apart from the scoring twins
ap = argparse.ArgumentParser()
ap.add_argument("task", choices=["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"])
ap.add_argument("--skill", type=Path, help="default: the version in skills/")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--no-open", action="store_true", help="do not open the browser (for checking that it works)")
a = ap.parse_args()
if a.seed >= 500:
    sys.exit("use a development seed (1-499) for watching")
path = a.skill or SKILLS / f"{a.task}.py"
if not path.exists():
    sys.exit(f"no skill: {path} (give one with --skill)")

log = Path(tempfile.gettempdir()) / "twin_watch.log"
with open(log, "w", encoding="utf-8") as fh:
    p = subprocess.Popen([sys.executable, "-m", "tem_twin3", "--no-browser", "--host", "127.0.0.1", "--web-host", "127.0.0.1",
                          "--port", str(PORT), "--link-port", str(LINK), "--workbench-port", str(BENCH), "--page-port", str(PAGE)],
                         cwd=TWIN_DIR, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                         start_new_session=os.name != "nt")    # its own process group, so _stop can stop it whole
    try:
        def wait(word, sec):
            t0 = time.time()
            while word not in log.read_text(encoding="utf-8", errors="replace"):
                if p.poll() is not None or time.time() - t0 > sec:
                    sys.exit(f"the twin did not become ready; log: {log}")
                time.sleep(0.5)
        wait("listening on", 90)
        url = f"http://127.0.0.1:{PAGE}/"
        print("screen:", url, flush=True)
        if not a.no_open:
            webbrowser.open(url)
        wait("Twin ready", 180)
        spec = importlib.util.spec_from_file_location("skill", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sk = bench()
        m = sk.connect(PORT)
        params, truth = sk.prepare(m, a.task, a.seed)
        print("Ready. The skill starts in 5 seconds.", flush=True)
        time.sleep(5)
        t0 = time.time()
        res = mod.run(m, **params)
        sec = time.time() - t0
        ok, det = sk.check(m, a.task, params, truth, res)
        print(f"{'PASS' if ok else 'FAIL'}  {sec:.1f} s  {det}", flush=True)
        try:
            input("Press Enter to close")
        except EOFError:
            pass
    finally:
        _stop(p)
