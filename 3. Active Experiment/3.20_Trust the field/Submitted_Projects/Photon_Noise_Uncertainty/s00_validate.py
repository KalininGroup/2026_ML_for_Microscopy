import json
import subprocess
import sys

# --- candidate settings, compared on the validation scenes only ---
CONFIGS = [  # looks, SNR_MIN, SPLIT_Z, FUTILITY, SE_MODE
    ("4,8,16", "4.0", "4.0", "99", "jackknife"),
    ("4,8,16", "4.0", "4.0", "1.5", "jackknife"),
    ("4,6,8,10,12,14,16", "4.0", "4.0", "1.5", "jackknife"),
    ("4,8,16", "4.0", "4.0", "1.5", "photon"),
    ("4,6,8,10,12,14,16", "4.0", "4.0", "1.5", "photon"),
    ("4,8,16", "4.0", "3.0", "1.5", "photon"),
    ("4,8,16", "4.0", "2.5", "1.5", "photon"),
    ("4,8,16", "2.0", "3.0", "1.5", "photon"),
    ("4,8,16", "8.0", "3.0", "1.5", "photon"),
    ("4,8,16", "4.0", "3.0", "2.5", "photon"),
]
FROZEN = ("4,8,16", "4.0", "3.0", "1.5", "photon")

# --- run each, keep the clean and stress summaries ---
grid = []
for cfg in CONFIGS + [FROZEN]:
    subprocess.run([sys.executable, "s01_evaluate.py", "validation"] + list(cfg), check=True,
                   stdout=subprocess.DEVNULL)
    s = json.load(open("results/validation/summary.json"))
    rec = dict(looks=cfg[0], snr_min=cfg[1], split_z=cfg[2], futility=cfg[3], se=cfg[4],
               clean=s["policies"]["clean"]["ours"], drift=s["policies"]["drift"]["ours"],
               starter_gate_clean=s["policies"]["clean"]["starter quality gate"])
    grid.append(rec)
    c = rec["clean"]
    print(cfg, "clean good %d wrong %d frames %.1f | drift wrong %d" % (
        c["good_accepts"], c["wrong_accepts"], c["mean_frames"], rec["drift"]["wrong_accepts"]))
json.dump(dict(frozen=FROZEN, grid=grid[:-1]), open("results/validation_grid.json", "w"), indent=1)
print("frozen:", FROZEN, "(the last run leaves results/validation at the frozen setting)")
