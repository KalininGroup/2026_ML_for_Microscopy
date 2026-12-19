import os
import subprocess
import sys
import time

# --- settings ---
PY = sys.executable
GRID = "--grid" in sys.argv          # also rerun the validation grid (about 12 min)

# --- public vacuum holograms (82 MB, CC BY 4.0) via the starter's checksum-verified downloader ---
t0 = time.time()
if not os.path.exists("data/public/manifest.json"):
    subprocess.run([PY, "-m", "holo_challenge.download", "--output", "data/public"], check=True)

# --- validation (choice of settings), held-out test, the starter's six scenes, experiment ---
if GRID:
    subprocess.run([PY, "s00_validate.py"], check=True)
for split in ["validation", "test", "starter_validation", "starter_test"]:
    subprocess.run([PY, "s01_evaluate.py", split], check=True)
subprocess.run([PY, "s02_public.py"], check=True)
subprocess.run([PY, "s03_figures.py"], check=True)
print("done in %.0f s" % (time.time() - t0))
