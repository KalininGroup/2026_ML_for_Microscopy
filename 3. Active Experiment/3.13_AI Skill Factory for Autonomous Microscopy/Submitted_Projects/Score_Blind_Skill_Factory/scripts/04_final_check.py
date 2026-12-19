r"""04: final check. Score the skills in skills/ on seeds never used in development (1000 and above).

Starts a headless twin (the method in the kit README) itself, and scores with 02_score_skills.py as it is.
**Stop other computations first, and run it only once, at the end.** Once you re-select skills after seeing
the result, those seeds can no longer be used for a final check.

Usage:
  .venv/bin/python scripts/04_final_check.py                  # seeds 1001-1010, five tasks
  .venv/bin/python scripts/04_final_check.py --seeds 5 --tasks tem_autofocus
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factory.twin import twin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder", nargs="?", default=str(ROOT / "skills"), help="folder of skills (default: skills/)")
ap.add_argument("--first-seed", type=int, default=1001)
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--name", default="final_headless")
ap.add_argument("--tasks", nargs="*", default=None)
ap.add_argument("--out", default=None, help="folder for the record (default: results/runs/)")
a = ap.parse_args()
if a.first_seed < 1000:
    sys.exit("final-check seeds must be 1000 or above")

cmd = [sys.executable, "-W", "ignore", str(ROOT / "scripts" / "02_score_skills.py"), a.folder,
       "--name", a.name, "--seeds", str(a.seeds), "--first-seed", str(a.first_seed)]
if a.tasks:
    cmd += ["--tasks", *a.tasks]
if a.out:
    cmd += ["--out", a.out]
with twin(headless=True):
    sys.exit(subprocess.run(cmd, cwd=ROOT).returncode)
