import json
import numpy as np
import temview_kit as tk

# --- settings ---
N = 80
SEED = 4
DF_RANGE = (-150.0, -20.0)          # nm, as in kit challenge 03
A1_MAX = 30.0                       # nm
COUNTS = 200                        # e / px for the noisy copy
OUT = "results/f4_ctf_fit.json"

# --- known defocus and astigmatism, noise-free and Poisson images, TEM-view's own CTF fit ---
rng = np.random.default_rng(SEED)
tem = tk.connect()
rows = []
for i in range(N):
    df = float(rng.uniform(*DF_RANGE))
    a1 = float(rng.uniform(0, A1_MAX))
    ang = float(rng.uniform(0, 180))
    tem.move(float(rng.uniform(-400, 400)), float(rng.uniform(-400, 400)))
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=df)
    tem.aberrations(A1=(a1, ang))
    a = tem.acquire()
    img = a.image.astype(float)
    pix = a.calibration["pixel_A"]
    for label, im in (("noise-free", img), ("200 e/px", rng.poisson(COUNTS * img / img.mean()).astype(float))):
        f = tem.fit_ctf_image(im, pix, kV=200, Cs_mm=1.2)
        rows.append({"true_df": df, "true_a1": a1, "data": label, "fit_df": f["defocus_nm"],
                     "fit_a1": f["astigmatism_nm"], "score": f.get("score")})
tem.aberrations(A1=(0.0, 0.0))

# --- summary: bias where the fit works, and where it fails ---
res = {"cases": rows}
for label in ("noise-free", "200 e/px"):
    r = [x for x in rows if x["data"] == label]
    e = np.array([x["fit_df"] - x["true_df"] for x in r])
    t = np.array([x["true_df"] for x in r])
    good = np.abs(e) < 10
    near = t > -80
    res[label] = {"median_df_error_nm": round(float(np.median(e[good])), 2),
                  "gross_failures_near_focus(df>-80)": "%d / %d" % ((~good & near).sum(), near.sum()),
                  "gross_failures_far(df<=-80)": "%d / %d" % ((~good & ~near).sum(), (~near).sum())}
    print(label, res[label])
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
