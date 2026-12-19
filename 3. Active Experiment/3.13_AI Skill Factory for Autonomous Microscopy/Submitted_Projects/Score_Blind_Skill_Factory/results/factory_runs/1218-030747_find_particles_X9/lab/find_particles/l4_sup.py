import sys, math, collections
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
exec(open("results/factory_runs/1218-030747_find_particles_X9/lab/find_particles/l4_focana.py").read().split("for r in D[\"res\"]:")[0])


def big_objects(r, valid, px, lo_ref, el_max=2.5):
    """compact filled outline regions (fringe energy) and compact large dark blobs -> list of (cx, cy, D_raw_nm, el)"""
    out = []
    for (cx, cy, dr, el, e) in mod._edge_blobs(r, valid, px, lo_ref, el_max=el_max):
        out.append((cx, cy, dr, el))
    return out


for k in (2, 3, 4):
    r = D["res"][k]
    d, px = r["img"].astype(float), r["px"]
    fl = mod._flat(d, px)
    found = mod._detect(d, px, lo, hi, asp, {}, flat=fl)
    found = [f for f in found if 20 < f[0] < 1004 and 20 < f[1] < 1004]
    cnt, lab, nw, nm = classify(found, r["centre"], px)
    print("off", r["off"], "baseline found", len(found), "matched", nm, "P %.2f" % (nm / len(found)), dict(cnt))
    for ref in (hi, 2 * hi):
        bo = big_objects(fl[0], fl[1], px, ref)
        for fac in (1.0, 1.5, 2.0):
            keep = []
            for f in found:
                Lm = f[2] * (f[3] ** 2 / 1.5) ** (1.0 / 3.0)
                inside = False
                for (bx, by, bd, bel) in bo:
                    if math.hypot(f[0] - bx, f[1] - by) * px < 0.5 * bd and bd > fac * Lm:
                        inside = True; break
                if not inside:
                    keep.append(f)
            cnt2, lab2, nw2, nm2 = classify(keep, r["centre"], px)
            print("   ref %d fac %.1f  n_big %d  kept %d matched %d P %.2f R %.2f  %s" % (ref, fac, len(bo), len(keep), nm2, nm2 / max(len(keep), 1), nm2 / nw2, dict(cnt2)))
