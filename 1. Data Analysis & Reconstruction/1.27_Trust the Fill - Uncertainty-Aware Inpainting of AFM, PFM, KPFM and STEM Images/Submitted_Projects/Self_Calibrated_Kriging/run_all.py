import os
import subprocess
import sys

# --- settings ---
STEPS = [["s00_fetch.py"], ["s00_baseline.py"],
         ["s01_krige.py", "afm_height,pfm_amplitude,topography,kpfm,stem", "final"],
         ["s02_figures.py"], ["s03_score.py", "preds/final/"]]

env = dict(os.environ, OMP_NUM_THREADS="2")
for step in STEPS:
    print("==", " ".join(step), flush=True)
    subprocess.run([sys.executable] + step, check=True, env=env)
print("done")
