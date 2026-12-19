"""Offline table for rods on seed 257 (try0 run): candidates vs truth. usage: ana80.py"""
import json
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
J = json.load(open(LAB + "exp70_s257.json"))
T = np.array(J["truth"])          # x, y, eq, aspect
W = np.array(J["wanted"])
print("truth", T.shape, "wanted", W.sum(), J["params"])
kept = np.array(J["kept"])        # x y col row eq aspect z weak centrality n_views
print("kept", kept.shape)
pos = np.array(J["positions"])
print("returned", pos.shape)
# truth statistics
print("truth eq quantiles all", np.percentile(T[:, 2], [5, 25, 50, 75, 95]))
print("truth aspect quantiles all", np.percentile(T[:, 3], [5, 25, 50, 75, 95]))
print("wanted eq", np.percentile(T[W, 2], [5, 25, 50, 75, 95]), "aspect", np.percentile(T[W, 3], [5, 25, 50, 75, 95]))
rods = T[:, 3] >= 2.0
print("n truth with aspect>=2:", rods.sum(), "of which wanted", (rods & W).sum())
print("n truth aspect<2", (~rods).sum())
# tolerance
def tol(d):
    return 0.5 * d + 5.0
# nearest truth for each kept candidate
from scipy.spatial import cKDTree
tt = cKDTree(T[:, :2])
d, idx = tt.query(kept[:, :2])
print("kept candidates:", len(kept))
# for each wanted truth: nearest kept candidate within tol
kt = cKDTree(kept[:, :2])
dw, iw = kt.query(T[W, :2])
tw = tol(T[W, 2])
has = dw <= tw
print("wanted with a kept candidate within tol: %d / %d" % (has.sum(), W.sum()))
# of those, how many are returned (matched in positions)
pt = cKDTree(pos)
dp, ip = pt.query(T[W, :2])
print("wanted with a returned position within tol: %d" % (dp <= tw).sum())
# for wanted with candidate, estimated eq/aspect vs true
Tw = T[W]
c = kept[iw[has]]
print("candidate eq/true eq median", np.median(c[:, 4] / Tw[has, 2]), "IQR", np.percentile(c[:, 4] / Tw[has, 2], [25, 75]))
print("candidate aspect / true aspect median", np.median(c[:, 5] / Tw[has, 3]), np.percentile(c[:, 5] / Tw[has, 3], [25, 75]))
print("cand aspect quantiles", np.percentile(c[:, 5], [5, 25, 50, 75, 95]), "true", np.percentile(Tw[has, 3], [5, 25, 50, 75, 95]))
print("cand weak frac", c[:, 7].mean(), "n_views mean", c[:, 9].mean())
ret = (dp[has] <= tw[has])
print("among candidate-having wanted: returned %d, not returned %d" % (ret.sum(), (~ret).sum()))
nr = ~ret
print("not returned: cand eq", np.percentile(c[nr, 4], [10, 50, 90]), "cand aspect", np.percentile(c[nr, 5], [10, 50, 90]), "true eq", np.percentile(Tw[has][nr, 2], [10, 50, 90]), "true asp", np.percentile(Tw[has][nr, 3], [10, 50, 90]))
print("not returned: weak frac", c[nr, 7].mean(), "z", np.percentile(c[nr, 6], [10, 50, 90]))
print("returned: z", np.percentile(c[ret, 6], [10, 50, 90]))
# classification of reasons
lo, hi = J["params"]["size_nm"]; alo, ahi = J["params"]["aspect"]
print("reasons for not returned (cand est): eq<lo %d, eq>hi %d, aspect<0.8alo %d, weak %d" % (
    (c[nr, 4] < lo).sum(), (c[nr, 4] > hi).sum(), (c[nr, 5] < 0.8 * alo).sum(), (c[nr, 7] > 0).sum()))
# false returns: what are they in truth?
dpos, ipos = tt.query(pos)
tp = tol(T[ipos, 2])
match = dpos <= tp
print("returned", len(pos), "within tol of any truth particle:", match.sum())
print("  of those wanted: ", W[ipos][match].sum(), " unwanted (any truth) : ", (~W[ipos][match]).sum())
um = match & ~W[ipos]
print("  unwanted nearest: aspect quantiles", np.percentile(T[ipos[um], 3], [10, 50, 90]) if um.any() else None, "eq", np.percentile(T[ipos[um], 2], [10, 50, 90]) if um.any() else None)
print("  returned with no truth particle in tol:", (~match).sum())
# unwanted rods: what fraction of unmatched are rods of wrong size?
unw = ~W
print("unwanted truth: aspect>=2.4:", (T[unw, 3] >= 2.4).sum(), "aspect>=2.4 and eq<lo", ((T[unw, 3] >= 2.4) & (T[unw, 2] < lo)).sum(), "eq>hi", ((T[unw, 3] >= 2.4) & (T[unw, 2] > hi)).sum(), "aspect<3", ((T[unw, 3] >= 2.4) & (T[:, 3][unw] < alo)).sum())
# duplicates: returned positions that fall on an already matched wanted particle
from collections import Counter
mw = Counter()
for i in np.where(match & W[ipos])[0]:
    mw[int(ipos[i])] += 1
print("wanted particles hit by >1 returned positions:", sum(1 for v in mw.values() if v > 1), "extra hits", sum(v - 1 for v in mw.values()))
