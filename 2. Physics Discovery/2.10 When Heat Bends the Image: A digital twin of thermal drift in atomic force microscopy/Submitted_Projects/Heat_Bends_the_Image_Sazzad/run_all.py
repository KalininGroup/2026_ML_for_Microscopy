import subprocess
import sys
import time

# --- run every step in order (under a minute on a CPU) ---
STEPS = ["s01_simulate.py", "s02_scans.py", "s03_programmes.py", "s04_estimate.py",
         "s06_sensitivity.py", "s05_figures.py"]
t0 = time.time()
for step in STEPS:
    print("==", step, flush=True)
    subprocess.run([sys.executable, step], check=True)
print("done in %.0f s" % (time.time() - t0))
