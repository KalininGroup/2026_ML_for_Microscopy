import os
import subprocess
import sys
from pathlib import Path

# --- settings ---
ROOT = Path(__file__).resolve().parent
WORKERS = 2          # parallel feature workers; set to your core count
STEPS = ["s00_fetch_data.py", "s01_masks.py", "s02_features.py", "s03_train_eval.py",
         "s04_physics.py", "s05_stats_figures.py"]

# one thread per process: the feature workers already use every core
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
for step in STEPS:
    script = str(ROOT / "pipeline" / step)
    print("==", step, flush=True)
    if step == "s02_features.py":
        procs = []
        for k in range(WORKERS):
            procs.append(subprocess.Popen([sys.executable, script, str(k), str(WORKERS)], env=env))
        for p in procs:
            assert p.wait() == 0, step
    else:
        subprocess.run([sys.executable, script], env=env, check=True)
print("done: figures/ and work/results/")
