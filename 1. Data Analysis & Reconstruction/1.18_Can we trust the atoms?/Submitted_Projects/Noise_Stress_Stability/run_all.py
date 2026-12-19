import os
import subprocess
import sys
import time

# --- settings ---
PY = sys.executable
EXP = "data/prepared/experimental"
LADDER = "data/prepared/ladder-30"
CLI = [PY, "-m", "atoms_challenge.cli"]

# --- public data via the starter's checksum-verified downloader ---
t0 = time.time()
if not os.path.exists(EXP + "/manifest.csv"):
    subprocess.run(CLI + ["download"], check=True)
    subprocess.run(CLI + ["prepare", "--source", "data/raw/experimental_test_set.pkl",
                          "--out", EXP], check=True)
if not os.path.exists(LADDER + "/manifest.csv"):
    subprocess.run(CLI + ["download", "--kind", "ladder", "--allow-large"], check=True)
    subprocess.run(CLI + ["prepare", "--kind", "ladder", "--allow-large",
                          "--source", "data/raw/simulated_SSIM_test_set.pkl",
                          "--max-scenes", "30", "--out", LADDER], check=True)

# --- method + audit on each split (validation was used for every choice) ---
runs = [[LADDER, "validation", "outputs/validation"],
        [LADDER, "test", "outputs/test"],
        [EXP, "all", "outputs/experimental"]]
for data, split, out in runs:
    subprocess.run([PY, "s01_trust.py", data, split, out], check=True)

# --- analysis and figures ---
subprocess.run([PY, "s02_analysis.py"], check=True)
subprocess.run([PY, "s03_figures.py"], check=True)

# --- official scorer on two frozen pipelines, as a cross-check ---
for m in ["raw", "gauss1"]:
    subprocess.run(CLI + ["evaluate", "--data", EXP, "--predictions",
                          "outputs/experimental/predictions_%s.csv" % m,
                          "--out", "outputs/rescored_experimental_%s" % m], check=True)
print("done in %.0f s" % (time.time() - t0))
