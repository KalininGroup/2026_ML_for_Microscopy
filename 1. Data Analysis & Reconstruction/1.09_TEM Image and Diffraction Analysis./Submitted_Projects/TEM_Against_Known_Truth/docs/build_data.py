"""Rebuild the website's images and docs/data.js from the repository's data.

Run from the repository root:  python docs/build_data.py   (needs numpy, pandas, pillow)
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

DATA = "03-analysis-ground-truth/data"


def save(a, name, lo=0.5, hi=99.5):
    a0, a1 = np.percentile(a, [lo, hi])
    u8 = (np.clip((a - a0) / max(a1 - a0, 1e-9), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(u8).save(f"docs/img/{name}.jpg", quality=88)


cases = pd.read_csv(f"{DATA}/cases.csv").set_index("case")
pred = pd.read_csv("predictions.csv")
os.makedirs("docs/img", exist_ok=True)
ctf, diff = [], []
for r in pred.itertuples():
    c = cases.loc[r.case]
    z = np.load(f"{DATA}/{c['file']}", allow_pickle=False)
    if r.case.startswith("ctf"):
        img = z["image"].astype(float)
        save(img, r.case)
        save(np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean())))), r.case + "-ps", 2, 99.5)
        ctf.append(dict(id=r.case, dose=str(c["counts_per_px"]), px=float(c["pixel_A"]), kV=float(c["kV"]),
                        cs=float(c["Cs_mm"]), df=r.defocus_nm, a=r.astigmatism_nm, ang=r.astigmatism_deg))
    else:
        p = z["pattern"].astype(float)
        save(np.log1p(np.maximum(p, 0)), r.case, 1, 99.9)
        diff.append(dict(id=r.case, dose=str(c["counts_per_px"]), cl=float(c["camera_length_mm"]),
                         k=float(c["k_per_px_invA"]), spec=r.specimen, a=r.a_A))
with open("docs/data.js", "w") as f:
    f.write("window.CASES=" + json.dumps({"ctf": ctf, "diff": diff}, separators=(",", ":")) + ";\n")
print(len(ctf), "CTF cases,", len(diff), "diffraction cases")
