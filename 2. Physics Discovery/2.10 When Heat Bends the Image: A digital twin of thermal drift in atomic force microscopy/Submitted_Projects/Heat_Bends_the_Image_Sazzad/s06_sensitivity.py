import json
import os
import subprocess
import sys
import numpy as np

# --- settings: parameters scaled by these factors, nominal programme P1 ---
FACTORS = [0.5, 2.0]
CASES = [("scanner heat capacity", "capacity", "scanner"),
         ("holder-scanner conductance", "link", "holder-scanner"),
         ("head drift coefficient (x, y)", "coef", "head"),
         ("clamp slip play", "slip", "play_nm")]
PROGRAMME = "programmes/P1_nominal.json"
OUT = "outputs/sensitivity"
FRAME_S = 512
os.makedirs(OUT, exist_ok=True)

# --- run the twin for each modified model and summarise drift ---
base = json.load(open("model.json"))
rows = []
runs = [("nominal", None, None, 1.0)] + [(c[0], c[1], c[2], f) for c in CASES for f in FACTORS]
for label, kind, key, f in runs:
    m = json.loads(json.dumps(base))
    if kind == "capacity":
        m["capacity_J_per_K"][m["nodes"].index(key)] *= f
    if kind == "link":
        a, b = key.split("-")
        for link in m["links_W_per_K"]:
            if link[0] == a and link[1] == b:
                link[2] *= f
    if kind == "coef":
        m["drift_nm_per_K"]["x"][key] *= f
        m["drift_nm_per_K"]["y"][key] *= f
    if kind == "slip":
        m["slip_x"][key] *= f
    tag = "nominal" if kind is None else "%s_%s" % (key.replace(" ", ""), f)
    path = os.path.join(OUT, tag + ".json")
    json.dump(m, open(path, "w"), indent=1)
    subprocess.run([sys.executable, "s01_simulate.py", path, os.path.join(OUT, tag), PROGRAMME],
                   check=True, stdout=subprocess.DEVNULL)
    d = np.load(os.path.join(OUT, tag, "P1_nominal.npz"))
    sp = d["setpoint"]
    lat = d["drift"][:, :2]
    plateau = int(np.argmax(sp >= sp.max() - 1e-9))
    i0 = plateau + 10 * 60
    rows.append(dict(change=label, factor=f,
                     frame_drift_10min_into_hold_nm=float(np.hypot(*(lat[i0 + FRAME_S] - lat[i0]))),
                     drift_last_10min_of_hold_nm=float(np.hypot(*(lat[plateau + 40 * 60 - 1] - lat[plateau + 30 * 60]))),
                     residual_after_cooling_x_nm=float(d["drift"][-1, 0]),
                     max_lateral_nm=float(np.hypot(lat[:, 0], lat[:, 1]).max())))
    r = rows[-1]
    print("%-32s x%.1f | frame drift 10 min into hold %5.1f nm | last 10 min of hold %5.1f nm | residual x %5.0f nm" % (
        label, f, r["frame_drift_10min_into_hold_nm"], r["drift_last_10min_of_hold_nm"],
        r["residual_after_cooling_x_nm"]))
json.dump(rows, open("outputs/sensitivity.json", "w"), indent=1)
print("saved outputs/sensitivity.json")
