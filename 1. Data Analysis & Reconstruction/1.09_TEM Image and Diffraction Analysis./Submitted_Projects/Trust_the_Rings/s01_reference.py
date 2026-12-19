# The reference: TEM-view's own CTF fitter (emskills ctf-fitter) on the synthetic and the real cases.
import csv
import numpy as np
import temview_kit as tk

# --- settings ---
SETS = {"synthetic": "synthetic", "challenge": "data"}
OUT = "results/reference_{}.csv"

import os  # noqa: E402
os.makedirs("results", exist_ok=True)
tem = tk.connect()
for name, root in SETS.items():
    rows = []
    for c in csv.DictReader(open(root + "/cases.csv")):
        if c["part"] != "ctf":
            continue
        img = np.load(root + "/" + c["file"])["image"]
        r = tem.fit_ctf_image(img, float(c["pixel_A"]), float(c["kV"]), float(c["Cs_mm"]))
        rows.append({"case": c["case"], "defocus_nm": r["defocus_nm"], "astigmatism_nm": r["astigmatism_nm"],
                     "astigmatism_deg": r["astigmatism_deg"], "specimen": "", "a_A": ""})
    with open(OUT.format(name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), "reference fits")
