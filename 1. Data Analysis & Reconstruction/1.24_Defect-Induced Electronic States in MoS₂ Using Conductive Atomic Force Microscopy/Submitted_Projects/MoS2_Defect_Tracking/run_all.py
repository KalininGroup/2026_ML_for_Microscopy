import subprocess
import sys

# --- settings ---
STEPS = ["s01_drift.py", "s02_defects_iv.py", "s03_physics.py", "s04_figures.py"]

for step in STEPS:
    print("==", step, flush=True)
    subprocess.run([sys.executable, step], check=True)
print("done: results/ and figures/")
