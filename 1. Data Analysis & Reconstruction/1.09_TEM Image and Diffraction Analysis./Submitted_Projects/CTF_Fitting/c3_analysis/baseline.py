"""C3 baseline: kit fit_ctf_image on every CTF case -> c3_analysis/predictions_baseline.csv.
Run from repo root with PYTHONPATH set (see shared/ENV.txt):  python c3_analysis/baseline.py
"""
import csv, os, numpy as np
import temview_kit as tk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tem-view-hackathon-2026", "challenges", "03-analysis-ground-truth", "data")
tem = tk.connect()
out = []
for r in csv.DictReader(open(os.path.join(D, "cases.csv"))):
    if r["part"] != "ctf":
        continue
    img = np.load(os.path.join(D, r["file"]))["image"]
    f = tem.fit_ctf_image(img, float(r["pixel_A"]), float(r["kV"]), float(r["Cs_mm"]))
    out.append(dict(case=r["case"], dose=r["counts_per_px"], **{k: f.get(k) for k in f}))
    print(out[-1], flush=True)
keys = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]
with open(os.path.join(ROOT, "c3_analysis", "predictions_baseline.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, keys, extrasaction="ignore"); w.writeheader()
    for o in out:
        w.writerow(o)
