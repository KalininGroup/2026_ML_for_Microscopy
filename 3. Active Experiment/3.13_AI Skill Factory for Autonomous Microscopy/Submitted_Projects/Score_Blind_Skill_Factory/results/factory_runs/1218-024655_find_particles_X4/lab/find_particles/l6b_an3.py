"""Offline: effect of the halo-corrected aspect limit on compact blobs (round query), seed 16 old detections."""
import pickle
import sys

import numpy as np

LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
RECT_W = 4.0 / np.sqrt(12.0)
d = pickle.load(open(LAB + "l6b_s16.pkl", "rb"))
P = d["params"]; ox, oy = d["ox"], d["oy"]
det = np.array(d["res"]["detections"])  # x, y, eqd, a, de, dA, L, W, dark
h = d["res"]["halo_nm_on_diameter"]; m = 0.5 * d["res"]["pixel_nm"]
tx = np.array([p["x"] - ox for p in d["particles"]]); ty = np.array([p["y"] - oy for p in d["particles"]])
D = np.array([p["D"] for p in d["particles"]]); A = np.array([p["asp"] for p in d["particles"]])
want = (D >= P["size_nm"][0]) & (D <= P["size_nm"][1]) & (A >= P["aspect"][0]) & (A <= P["aspect"][1])
ret = []
for e in det:
    dA, L, W = e[5], e[6], e[7]
    if abs(e[0]) > 3000 or abs(e[1]) > 3000 or L > 600:
        continue
    asp = L / max(W, 1e-6)
    if asp > 1.6:
        dr = max(W / RECT_W - h, 4.0); lr = max(L - h, dr)
        lo = (1.5 * ((W - m) / RECT_W - h) ** 2 * (L - m - h)) ** (1 / 3) if min((W - m) / RECT_W - h, L - m - h) > 0 else 0
        e_lo, e_hi = lo, (1.5 * max((W + m) / RECT_W - h, 4) ** 2 * max(L + m - h, 4)) ** (1 / 3)
        a_lo = (L - m - h) / max((W + m) / RECT_W - h, 4.0); a_hi = 99
    else:
        e_lo, e_hi, a_lo, a_hi = max(dA - m - h, 1), max(dA + m - h, 1), max(1.0, (L - m - h) / max(W + m - h, 3.0)), 1.0
    if e_hi >= P["size_nm"][0] and e_lo <= P["size_nm"][1] and a_hi >= P["aspect"][0]:
        ret.append((e[0], e[1], a_lo, asp, L, W, dA))
ret = np.array(ret)


def tally(sel):
    g = 0
    for x, y, *_ in sel:
        dd = np.hypot(tx - x, ty - y); j = int(np.argmin(dd))
        if dd[j] <= 0.5 * D[j] + 5 and want[j]:
            g += 1
    return g


base = tally(ret)
print("seed 16: old window returns", len(ret), "good", base, "F1 %.3f" % (2 * base / (len(ret) + 154)))
for lim in (1.6, 1.7, 1.8, 2.0):
    keep = ret[ret[:, 2] <= lim] if lim != 1.6 else ret[ret[:, 2] <= P["aspect"][1]]
    g = tally(keep)
    print(" a_lo <= %.1f: returns %d good %d F1 %.3f   removed %d (good among them %d)" % (
        lim, len(keep), g, 2 * g / (len(keep) + 154), len(ret) - len(keep), base - g))
