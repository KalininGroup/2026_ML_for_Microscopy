"""Measured blob size vs true equivalent diameter, for components matched to a truth round particle."""
import sys, math
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4h import *

key = sys.argv[1] if len(sys.argv) > 1 else "U8000"
a = Z[key]
dets, info = S._detect(a, px, LO, k_thr=3.0, closing=2)
pts = info["pts"]
tr = np.array([[tcol[i], trow[i]] for i in range(len(P))])
rows = []
ii = np.where(inner & (P[:, 3] <= 1.6))[0]
for dd in dets:
    if dd["cut"]:
        continue
    dist = np.hypot((tcol[ii] - dd["col"]) * px, (trow[ii] - dd["row"]) * px)
    j = int(np.argmin(dist))
    i = ii[j]
    # isolated truth: no other truth particle within 80 nm
    dall = np.hypot((tcol - tcol[i]) * px, (trow - trow[i]) * px)
    nn = int(((dall < 80) & inner).sum()) - 1
    if dist[j] <= 0.5 * P[i, 2] + 5:
        rows.append((P[i, 2], 2 * math.sqrt(dd["area"] / math.pi) * px, dd["area"], dd["solidity"], dd["z"], nn, dd["major"] / dd["minor"], i))
R = np.array(rows)
print(key, "matched comps", len(R))
bins = [5, 8, 10, 12, 15, 20, 25, 30, 35, 40, 60]
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    s = (R[:, 0] >= lo_) & (R[:, 0] < hi_) & (R[:, 5] == 0)
    if s.sum() == 0:
        continue
    print("true d %2d-%2d  isolated n=%3d  meas d_area median %.1f  q10 %.1f q90 %.1f  ratio med %.2f  z med %.1f  solidity med %.2f" % (
        lo_, hi_, s.sum(), np.median(R[s, 1]), np.percentile(R[s, 1], 10), np.percentile(R[s, 1], 90),
        np.median(R[s, 1] / R[s, 0]), np.median(R[s, 4]), np.median(R[s, 3])))
print("not isolated:")
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    s = (R[:, 0] >= lo_) & (R[:, 0] < hi_) & (R[:, 5] > 0)
    if s.sum() == 0:
        continue
    print("true d %2d-%2d  n=%3d  meas d_area median %.1f  ratio med %.2f" % (lo_, hi_, s.sum(), np.median(R[s, 1]), np.median(R[s, 1] / R[s, 0])))
# how many wanted/truth particles have a matched component at all, by size
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    s = inner & (P[:, 2] >= lo_) & (P[:, 2] < hi_) & (P[:, 3] <= 1.6)
    hit = set(R[:, 7].astype(int))
    print("true d %2d-%2d: n in tile %3d, with component %3d" % (lo_, hi_, s.sum(), sum(1 for i in np.where(s)[0] if i in hit)))
