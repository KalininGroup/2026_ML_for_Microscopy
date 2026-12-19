# Make synthetic "mystery instruments" with known answers, the same way mystery-A was recorded:
# the twin's noise-free acquisitions, scaled to a mean of 200 counts per pixel, then Poisson noise.
import json
import os
import shutil
import numpy as np
import temview_kit as tk

# --- settings ---
KIT = "/home/claude/next/TEM-view-hackathon-2026"
MYSTERY = KIT + "/challenges/01-twin-vs-reality/data/mystery-A"
OUT = "synthetic"
N_INST = 12
SEED = 3701
MEAN_COUNTS = 200.0

# --- the fields to fit and their allowed ranges (from the challenge's README.json) ---
info = json.load(open(MYSTERY + "/README.json"))
ranges = info["fit_these"]
tem_info = info["files"]["tem_focal_series.npz"]
stem_info = info["files"]["stem_haadf_sto.npz"]
diff_info = info["files"]["diffraction_au.npz"]

rng = np.random.default_rng(SEED)
tem = tk.connect()
base = tem.profile()
os.makedirs(OUT, exist_ok=True)
# the default instrument, the baseline a fit has to beat
json.dump(base, open("default_profile.json", "w"), indent=1)

for i in range(N_INST):
    # --- draw a random instrument inside the allowed ranges ---
    prof = dict(base)
    for k in ranges:
        lo, hi = ranges[k]["allowed"]
        prof[k] = float(rng.uniform(lo, hi))
    prof["name"] = "synthetic instrument %02d" % i
    tem.set_profile(prof)
    true_prof = tem.profile()

    # --- TEM focal series ---
    imgs = []
    for df in tem_info["defocus_nm_nominal"]:
        tem.set(mode="tem", specimen="au", kV=200, corrector=False,
                fov_nm=tem_info["fov_nm_nominal"], dose=tem_info["dose_e_per_A2"],
                defocus_nm=float(df))
        a = tem.acquire().arrays["image"].astype(np.float64)
        imgs.append(rng.poisson(MEAN_COUNTS * a / a.mean()))
    imgs = np.array(imgs, dtype=np.float32)

    # --- diffraction ---
    tem.set(mode="diff", specimen="au", kV=200,
            camera_length_mm=diff_info["camera_length_mm_nominal"])
    a = tem.acquire().arrays["pattern"].astype(np.float64)
    pat = rng.poisson(MEAN_COUNTS * a / a.mean()).astype(np.float32)

    # --- HAADF-STEM ---
    tem.set(mode="stem", specimen="sto", kV=200, corrector=True,
            convergence_mrad=stem_info["convergence_mrad"],
            fov_nm=stem_info["fov_nm_nominal"], detector="haadf")
    a = tem.acquire().arrays["image"].astype(np.float64)
    stem_img = rng.poisson(MEAN_COUNTS * a / a.mean()).astype(np.float32)

    # --- save like mystery-A, plus the answer key ---
    d = os.path.join(OUT, "inst_%02d" % i)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(d + "/tem_focal_series.npz", images=imgs,
                        defocus_nm_nominal=np.array(tem_info["defocus_nm_nominal"], float))
    np.savez_compressed(d + "/diffraction_au.npz", pattern=pat)
    np.savez_compressed(d + "/stem_haadf_sto.npz", image=stem_img)
    shutil.copy(MYSTERY + "/README.json", d + "/README.json")
    json.dump({"profile": true_prof}, open(d + "/ANSWER.json", "w"), indent=1)
    print("made", d, {k: round(true_prof[k], 4) for k in ranges})
