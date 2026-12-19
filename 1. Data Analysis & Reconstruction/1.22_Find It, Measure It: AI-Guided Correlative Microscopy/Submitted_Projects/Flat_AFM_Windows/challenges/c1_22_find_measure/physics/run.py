"""The two studies beside the main program, from the raw data to the figures: height from the BSD quadrants, silicon or tantalum in the wire."""
import os
import shutil
import subprocess
import sys
from fsdata import OUT, ROOT

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")          # one thread: the tree models then give the same folds every time
here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
if not os.path.isdir(os.path.join(ROOT, "wire_supp")):
    if subprocess.run([sys.executable, f"{here}/../fetch.py"]).returncode:
        sys.exit(1)
for s in ("register", "geometry", "evidence", "phases", "montecarlo", "si_or_ta", "si_or_ta_limits", "figures"):
    if s == "montecarlo" and "--no-simulation" in sys.argv:          # 35 minutes on 4 cores; the saved result is used instead
        shutil.copy(f"{here}/../results/montecarlo.json", OUT); continue
    print("==", s, flush=True)
    if subprocess.run([sys.executable, f"{here}/{s}.py"]).returncode:
        sys.exit(f"{s} failed")
