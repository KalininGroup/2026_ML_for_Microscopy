# Reproduce everything: predictions, policy and controls, figures.
import os
import subprocess
import sys

# --- settings ---
PY = sys.executable
STEPS = ["s01_predict.py", "s02_policy.py", "s03_figures.py"]

env = dict(os.environ, OMP_NUM_THREADS="1")   # much faster than oversubscribed OpenMP threads
for step in STEPS:
    print("running", step, flush=True)
    subprocess.run([PY, step], check=True, env=env)
print("done")
