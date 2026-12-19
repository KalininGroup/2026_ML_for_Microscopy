"""Writes outputs/1.09/predictions.csv for the 92 cases of the challenge (their answers are held by the organisers: nothing was submitted)."""
import csv, os
from multiprocessing import Pool
import numpy as np
from ctf import Fit
from diffraction import identify
D = "../../ext/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data/"; C = list(csv.DictReader(open(D + "cases.csv")))


def one(r):
    z = np.load(D + r["file"])
    if r["part"] == "ctf":
        o = Fit(z["image"].astype(float), float(r["pixel_A"]), float(r["kV"]), float(r["Cs_mm"])).run(); return dict(case=r["case"], **{k: round(o[k], 2) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")}, note="margin %.3f" % o["margin"])
    k, a, m, n = identify(z["pattern"], float(r["k_per_px_invA"])); return dict(case=r["case"], specimen=k, a_A=round(a, 4), note=f"margin {m:.2f}, spots {n}")


if __name__ == "__main__":
    with Pool(int(os.environ.get("WORKERS", 4))) as p: R = p.map(one, C, chunksize=1)
    w = csv.DictWriter(open("../../outputs/1.09/predictions.csv", "w"), ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A", "note"]); w.writeheader(); w.writerows(R); print(len(R), R[0]); print([(r["case"][5:], r["specimen"], r["a_A"], r["note"]) for r in R if "specimen" in r][24:])
    d = np.array([r["defocus_nm"] for r in R if "defocus_nm" in r]); a = np.array([r["astigmatism_nm"] for r in R if "defocus_nm" in r]); print("defocus range", d.min(), d.max(), "astigmatism", a.min(), a.max(), "outside the announced ranges:", int(((d < -152) | (d > -18) | (a > 42)).sum()))
