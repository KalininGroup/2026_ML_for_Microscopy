import subprocess
import sys
import time

# --- run every step in order (about 8 min on 2 CPU cores) ---
STEPS = ["s00_validate.py", "s01_benchmark.py", "s02_shift_analysis.py",
         "s03_feedback.py", "s04_twin.py", "s05_figures.py"]
t0 = time.time()
for step in STEPS:
    print("==", step, flush=True)
    subprocess.run([sys.executable, step], check=True)
print("done in %.0f s" % (time.time() - t0))
