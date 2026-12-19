"""2.2: static bond lengths. Si-C nearest-neighbour distance against the local C-C distance in the same frame and
neighbourhood (the ratio is independent of the pixel calibration), plus Si coordination (3-fold vs 4-fold).
Run: python sic_bond.py -> sic_bond.json"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from motion_test import S, D
HERE = Path(__file__).resolve().parent
C = np.load(D / "3DStack13-1-coord.npy", allow_pickle=True).item()
ratio, sic, cc_loc, coord = [], [], [], []
for f in sorted(C):
    a = np.asarray(C[f], float); xy = a[:, :2]; sp = a[:, 2]; t = cKDTree(xy)
    cc = t.query(xy[sp == 0], k=4)[0][:, 1:4]; cc_med = np.median(cc)
    for i in np.where(sp == 1)[0]:
        d, j = t.query(xy[i], k=6); d, j = d[1:], j[1:]
        nb = d < 1.35 * cc_med                                     # bonded neighbours
        if nb.sum() < 2 or (sp[j[nb]] == 1).any(): continue         # skip Si pairs / edges
        # local C-C: C-C bonds of C atoms within 6 A of the Si, excluding bonds to the Si
        near = [k for k in t.query_ball_point(xy[i], 6.0 / S) if sp[k] == 0 and k != i]
        if len(near) < 10: continue
        dd = t.query(xy[near], k=4)[0][:, 1:4].ravel(); loc = np.median(dd[dd < 1.35 * cc_med])
        sic.extend(d[nb] * S); cc_loc.append(loc * S); ratio.append(np.mean(d[nb]) / loc); coord.append(int(nb.sum()))
ratio = np.array(ratio); coord = np.array(coord)
print("Si sites used: %d (frames 0-49); coordination counts %s" % (len(ratio), dict(zip(*np.unique(coord, return_counts=True)))))
print("Si-C / local C-C ratio: median %.3f (IQR %.3f-%.3f)" % (np.median(ratio), *np.percentile(ratio, [25, 75])))
for c in (3, 4):
    if (coord == c).sum(): print("  %d-fold: ratio median %.3f (n %d) -> Si-C %.2f A at 1.42 A C-C" % (c, np.median(ratio[coord == c]), (coord == c).sum(), 1.42 * np.median(ratio[coord == c])))
print("Si-C at the FFT scale: median %.3f A; local C-C %.3f A" % (np.median(sic), np.median(cc_loc)))
json.dump(dict(n=len(ratio), ratio=ratio.tolist(), coordination=coord.tolist(), sic_A=np.array(sic).tolist()), open(HERE / "sic_bond.json", "w"))
