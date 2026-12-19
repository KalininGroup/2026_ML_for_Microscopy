r"""02: score skills with the official grader. Start the twin with 01_start_twin.py first.

Examples: .venv/bin/python scripts/02_score_skills.py --fast --seeds 3
          .venv/bin/python scripts/02_score_skills.py external/repo/skill_factory/example_skills --name baseline
Output: a copy of the scored skills and result.json in results/runs/<date-time>_<name>/
"""
import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from factory.paths import KIT, PORTS, RUNS, SKILLS

ap = argparse.ArgumentParser(description="Score skills")
ap.add_argument("folder", nargs="?", type=Path, default=SKILLS, help="folder of skills (default: skills/)")
ap.add_argument("--name", default="skills", help="name of the record")
ap.add_argument("--fast", action="store_true", help="use a twin started with --fast")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--first-seed", type=int, default=1)
ap.add_argument("--tasks", nargs="*", help="default: all five tasks")
ap.add_argument("--out", type=Path, default=RUNS, help="folder for the record (default: results/runs/)")
a = ap.parse_args()

files = sorted(a.folder.glob("*.py"))
if not files:
    sys.exit(f"no skills in: {a.folder}")

run_dir = a.out.resolve() / f"{datetime.now():%m%d-%H%M%S}_{a.name}{'_fast' if a.fast else ''}"
run_dir.mkdir(parents=True)
for f in files:
    shutil.copy2(f, run_dir)

cmd = [sys.executable, "-W", "ignore::DeprecationWarning", "-m", "mlm3.skills", str(run_dir),
       "--seeds", str(a.seeds), "--first-seed", str(a.first_seed),
       "--port", str(PORTS["fast" if a.fast else "headless"][0])]
if a.tasks:
    cmd += ["--tasks", *a.tasks]
code = subprocess.run(cmd, cwd=KIT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
print("record:", run_dir)
sys.exit(code)
