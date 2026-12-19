import csv, numpy as np
from multiprocessing import Pool
from origin import *
from dev import D, lab
from dev2 import power
def med(v, w):
    o = np.argsort(v); return float(np.interp(.5, (np.cumsum(w[o]) - w[o] / 2) / w.sum(), v[o]))
def one(c):
    z = np.load(f"{D}/{c['file']}"); p = Pair(z["frames"], z["stage_nm"], float(c["pixel_A"])); o = {}; cn = np.bincount(p.cell[p.ok]).astype(float)
    for i in range(5):
        for j in range(i + 1, 5):
            r = p.fit(i, j); ce = r["cells"]; g = np.isfinite(ce); w = cn[:len(ce)][g]; v = np.clip(ce[g], -1, 1.5)
            P, Q = power(p, i), power(p, j); k = p.ok & (p.k < .25); o[i, j] = (med(v, w), float((v * w).sum() / w.sum()), float(np.log(P[k].sum() / Q[k].sum())), np.hypot(*r["far_shift"]) * float(c["pixel_A"]) / 10)
    return c, o
if __name__ == "__main__":
    cs = sorted([c for c in csv.DictReader(open(D + "/cases.csv")) if c["case"] in lab], key=lambda c: (c["specimen"], lab[c["case"]]))
    for c, o in Pool(8).imap(one, cs):
        print(f"{lab[c['case']][:6]:6s}", c["case"][5:], c["specimen"], c["kV"], "dose/s", c["dose_e_per_A2_per_s"])
        for n, k in (("med", 0), ("mean", 1), ("logP", 2), ("shift nm", 3)): print(f"   {n:9s}", " ".join(f"{i}{j}:{v[k]:.2f}" for (i, j), v in o.items()), flush=True)
