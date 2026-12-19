"""Run tuned fitter (shared/ctf_fit.py) on the 60 provided CTF cases -> c3_analysis/predictions_ctf_v2.csv"""
import csv, os, sys
import numpy as np
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "shared"))
import ctf_fit as F
D = os.path.join(ROOT, "tem-view-hackathon-2026", "challenges", "03-analysis-ground-truth", "data")

def one(r):
    p = F.fit(np.load(os.path.join(D, r["file"]))["image"], float(r["pixel_A"]), float(r["kV"]), float(r["Cs_mm"]))
    return dict(case=r["case"], dose=r["counts_per_px"], **p)

if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(os.path.join(D, "cases.csv"))) if r["part"] == "ctf"]
    with Pool(20) as pool:
        out = pool.map(one, rows)
    kit = {r["case"]: r for r in csv.DictReader(open(os.path.join(ROOT, "c3_analysis", "predictions_baseline.csv")))}
    with open(os.path.join(ROOT, "c3_analysis", "predictions_ctf_v2.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "dose", "score"], extrasaction="ignore"); w.writeheader(); w.writerows(out)
    d = np.array([[o["defocus_nm"] - float(kit[o["case"]]["defocus_nm"]), o["astigmatism_nm"] - float(kit[o["case"]]["astigmatism_nm"])] for o in out])
    print("mine - kit: defocus mean %.2f sd %.2f max|.| %.1f ; astig mean %.2f sd %.2f" % (d[:, 0].mean(), d[:, 0].std(), abs(d[:, 0]).max(), d[:, 1].mean(), d[:, 1].std()))
    print("ncc by dose:", {k: round(float(np.mean([o["score"] for o in out if o["dose"] == k])), 2) for k in ("50", "200", "1000", "noise-free")})
